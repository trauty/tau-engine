#include "tau/render/settings.h"

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/components/reflect.h"
#include "tau/log.h"
#include "tau/reflection.h"
#include "tau/reflection_json.h"
#include "tau/rhi/context.h"
#include "tau/rhi/shader_shared.h"

#include "json/json.hpp"
#include <algorithm>
#include <bit>
#include <cstring>

namespace tau::renderer
{
    struct graphics_preset_ref_t
    {
        std::string name;
        // over the struct defaults in order: [the engine's high, a game's tweak]
        std::vector<data_ref_t<graphics_settings_t>> layers;
    };

    struct graphics_presets_t
    {
        std::vector<graphics_preset_ref_t> presets;
        std::string default_preset = "high";
        // a device on either fallback; empty: default_preset
        std::string compat_default_preset;
    };
} // namespace tau::renderer

namespace tau::renderer::settings
{
    namespace
    {
        // an asset the last resolve read: a new version resolves again
        struct watched_t
        {
            asset_handle_t handle;
            u32 version = 0;
        };

        asset_t<data_asset_t> g_table;
        std::string g_table_path;
        std::vector<watched_t> g_watched;
        std::vector<std::string> g_names;

        // the command line's: --preset until a select_preset, --set for good
        std::string g_args_preset;
        std::vector<nlohmann::json> g_set_layers;
        std::vector<nlohmann::json> g_set_debug_layers;
        std::vector<pin_t> g_pinned;
        std::vector<pin_t> g_debug_pinned;

        // the user's pick, empty: the table's default
        std::string g_user_preset;
        // the one in effect
        std::string g_preset;

        // defaults <- the preset's chain, as decoded and sanitized (quietly): what the user layer differs from
        graphics_settings_t g_preset_value;
        graphics_settings_t g_base;
        // the user layer: its values at its paths
        graphics_settings_t g_user;
        std::vector<u32> g_user_paths;

        graphics_settings_t g_settings;
        // the user's switches, and with --set over them
        render_debug_t g_debug_user;
        render_debug_t g_debug;
        u32 g_version = 1;
        bool g_clean = true;
        // fields logged out of range, quiet until they are valid again
        std::vector<std::string> g_reported;

        u32 version_of(asset_handle_t handle)
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
            return asset ? asset->version : 0;
        }

        const reflection::type_t& settings_type() { return *reflection::type_of<graphics_settings_t>(); }
        const reflection::type_t& debug_type() { return *reflection::type_of<render_debug_t>(); }

        bool contains(std::span<const u32> sorted, u32 path) { return std::ranges::binary_search(sorted, path); }

        bool contains(std::span<const pin_t> sorted, u32 path)
        { return std::ranges::binary_search(sorted, path, {}, &pin_t::path); }

        void sort_unique(std::vector<u32>& paths)
        {
            std::ranges::sort(paths);
            const auto [first, last] = std::ranges::unique(paths);
            paths.erase(first, last);
        }

        // the leaves are numbers, bools and enums: compared and copied as bytes
        template <typename T>
        const u8* leaf_of(const reflection::leaf_t& leaf, const T& value)
        { return reinterpret_cast<const u8*>(&value) + leaf.offset; }

        template <typename T>
        bool leaf_equal(const reflection::leaf_t& leaf, const T& a, const T& b)
        { return std::memcmp(leaf_of(leaf, a), leaf_of(leaf, b), leaf.field->type->size) == 0; }

        template <typename T>
        void copy_leaf(const reflection::leaf_t& leaf, T& to, const T& from)
        { std::memcpy(reinterpret_cast<u8*>(&to) + leaf.offset, leaf_of(leaf, from), leaf.field->type->size); }

        bool equal(const graphics_settings_t& a, const graphics_settings_t& b)
        {
            return std::ranges::all_of(settings_type().leaves,
                                       [&](const reflection::leaf_t& leaf) { return leaf_equal(leaf, a, b); });
        }

        // the leaves a plain JSON layer sets, pinned by text
        void collect_pins(const reflection::type_t& type, const nlohmann::json& layer, u32 parent,
                          const std::string& text, std::vector<pin_t>& out)
        {
            for (const reflection::field_t& field : type.fields)
            {
                const auto at = layer.find(field.name);
                if (at == layer.end()) { continue; }
                const u32 path = reflection::path_hash(parent, field.id);
                if (field.type->kind == reflection::kind_e::STRUCT && at->is_object())
                {
                    collect_pins(*field.type, *at, path, text, out);
                }
                else
                {
                    out.push_back({path, text});
                }
            }
        }

        // by path; a later --set of the same leaf wins, as its layer does
        void sort_pins(std::vector<pin_t>& pins)
        {
            std::ranges::stable_sort(pins, {}, &pin_t::path);
            std::vector<pin_t> out;
            for (pin_t& pin : pins)
            {
                if (!out.empty() && out.back().path == pin.path) { out.back() = std::move(pin); }
                else
                {
                    out.push_back(std::move(pin));
                }
            }
            pins = std::move(out);
        }

        bool preference(const reflection::leaf_t& leaf)
        { return reflection::attr<reflection::preference_t>(*leaf.field) != nullptr; }

        // the leaf paths a user layer's JSON names
        void named_paths(const reflection::type_t& type, const nlohmann::json& data, u32 parent, std::vector<u32>& out)
        {
            if (!data.is_object()) { return; }
            for (const reflection::field_t& field : type.fields)
            {
                const auto it = data.find(field.key());
                if (it == data.end()) { continue; }
                const u32 path = reflection::path_hash(parent, field.id);
                if (field.type->kind == reflection::kind_e::STRUCT) { named_paths(*field.type, *it, path, out); }
                else
                {
                    out.push_back(path);
                }
            }
        }

        // the user layer as plain JSON, nested as the struct
        void encode_user(const reflection::type_t& type, const u8* data, u32 parent, nlohmann::json& out)
        {
            for (const reflection::field_t& field : type.fields)
            {
                const u32 path = reflection::path_hash(parent, field.id);
                if (field.type->kind == reflection::kind_e::STRUCT)
                {
                    nlohmann::json inner = nlohmann::json::object();
                    encode_user(*field.type, data + field.offset, path, inner);
                    if (!inner.empty()) { out[field.key()] = std::move(inner); }
                }
                else if (contains(g_user_paths, path))
                {
                    out[field.key()] = reflection_json::to_json({field.type, data + field.offset});
                }
            }
        }

        // "shadows.first_cascade=2.5" -> {"shadows": {"first_cascade": 2.5}}
        // the value is JSON when it parses, a string otherwise (enum names)
        bool override_layer(std::string_view text, nlohmann::json& out)
        {
            const size_t eq = text.find('=');
            if (eq == std::string_view::npos || eq == 0 || eq + 1 == text.size()) { return false; }

            const std::string_view path = text.substr(0, eq);
            const std::string value_text(text.substr(eq + 1));

            nlohmann::json value = nlohmann::json::parse(value_text, nullptr, false);
            if (value.is_discarded()) { value = value_text; }

            out = nlohmann::json::object();
            nlohmann::json* at = &out;
            size_t start = 0;
            while (true)
            {
                const size_t dot = path.find('.', start);
                const std::string key(path.substr(start, dot == std::string_view::npos ? path.npos : dot - start));
                if (key.empty()) { return false; }
                if (dot == std::string_view::npos)
                {
                    (*at)[key] = std::move(value);
                    return true;
                }
                at = &(*at)[key];
                start = dot + 1;
            }
        }

        bool apply_layer(reflection::ref_t value, const nlohmann::json& layer, std::string_view source)
        {
            std::vector<std::string> rejected;
            reflection_json::apply(value, layer, &rejected);
            for (const std::string& r : rejected) { TAU_LOG_ERROR("SETTINGS", "{}: rejected {}", source, r); }
            return rejected.empty();
        }

        constexpr std::string_view DEBUG_PREFIX = "debug.";

        // each --set checked once: the accepted ones kept as layers (debug: those under debug., the prefix dropped)
        bool parse_overrides(const std::vector<std::string>& overrides)
        {
            g_set_layers.clear();
            g_set_debug_layers.clear();
            g_pinned.clear();
            g_debug_pinned.clear();
            bool ok = true;
            for (const std::string& text : overrides)
            {
                const bool debug = std::string_view(text).starts_with(DEBUG_PREFIX);
                nlohmann::json layer;
                if (!override_layer(std::string_view(text).substr(debug ? DEBUG_PREFIX.size() : 0), layer))
                {
                    TAU_LOG_ERROR("SETTINGS", "--set {}: expected struct.field=value", text);
                    ok = false;
                    continue;
                }

                graphics_settings_t graphics;
                render_debug_t debug_value;
                const reflection::ref_t scratch =
                    debug ? reflection::ref_of(debug_value) : reflection::ref_of(graphics);
                if (!apply_layer(scratch, layer, "--set " + text))
                {
                    ok = false;
                    continue;
                }
                if (debug)
                {
                    collect_pins(debug_type(), layer, 0, text, g_debug_pinned);
                    g_set_debug_layers.push_back(std::move(layer));
                }
                else
                {
                    collect_pins(settings_type(), layer, 0, text, g_pinned);
                    g_set_layers.push_back(std::move(layer));
                }
            }
            sort_pins(g_pinned);
            sort_pins(g_debug_pinned);
            return ok;
        }

        // the table's rows, the preset's chain over value; every asset it read watched
        bool apply_preset(graphics_settings_t& value)
        {
            g_watched = {
                {g_table.handle, version_of(g_table.handle)}
            };
            g_names.clear();
            const graphics_presets_t* table = data::get<graphics_presets_t>(g_table);
            if (table == nullptr)
            {
                TAU_LOG_ERROR("SETTINGS", "No preset table at {}, using the struct defaults", g_table_path);
                g_preset.clear();
                return false;
            }

            for (const graphics_preset_ref_t& row : table->presets) { g_names.push_back(row.name); }

            const std::string& asked = !g_args_preset.empty() ? g_args_preset : g_user_preset;
            const bool compat = ctx.caps.compat() && !table->compat_default_preset.empty();
            const std::string& wanted =
                !asked.empty() ? asked : (compat ? table->compat_default_preset : table->default_preset);
            auto row = std::ranges::find(table->presets, wanted, &graphics_preset_ref_t::name);
            bool ok = true;
            if (row == table->presets.end())
            {
                TAU_LOG_WARN("SETTINGS", "No preset '{}' in {}, using '{}'", wanted, g_table_path,
                             table->default_preset);
                row = std::ranges::find(table->presets, table->default_preset, &graphics_preset_ref_t::name);
                ok = false;
                if (row == table->presets.end())
                {
                    TAU_LOG_ERROR("SETTINGS", "{}: no default preset '{}'", g_table_path, table->default_preset);
                    g_preset.clear();
                    return false;
                }
            }

            g_preset = row->name;
            for (const data_ref_t<graphics_settings_t>& ref : row->layers)
            {
                const data_asset_t* layer = assets::get(asset_t<data_asset_t>{ref.handle});
                g_watched.push_back({ref.handle, layer ? layer->version : 0});
                if (layer == nullptr || layer->type_hash != reflection::type_hash<graphics_settings_t>())
                {
                    TAU_LOG_ERROR("SETTINGS", "Preset '{}': a layer names no graphics settings asset", g_preset);
                    ok = false;
                    continue;
                }
                ok &= data::decode(layer->type_hash, &value, layer->fields, assets::path_of(ref.handle));
            }
            return ok;
        }

        // the leaf paths any preset of the table sets
        std::vector<u32> preset_paths()
        {
            std::vector<u32> out;
            const graphics_presets_t* table = data::get<graphics_presets_t>(g_table);
            if (table == nullptr) { return out; }
            for (const graphics_preset_ref_t& row : table->presets)
            {
                for (const data_ref_t<graphics_settings_t>& layer : row.layers)
                {
                    const std::span<const u32> set = data::field_set(layer.handle);
                    out.insert(out.end(), set.begin(), set.end());
                }
            }
            sort_unique(out);
            return out;
        }

        // one sanitize pass: what each field it visited was and became; a change logs once, quiet until the field is
        // valid again
        struct pass_t
        {
            struct row_t
            {
                std::string path;
                std::string before;
                std::string after;
                bool changed = false;
            };

            std::vector<row_t> rows;

            row_t& row(std::string_view path)
            {
                const auto at = std::ranges::find(rows, path, &row_t::path);
                return at != rows.end() ? *at : rows.emplace_back(row_t{.path = std::string(path)});
            }

            // the fields' own ranges (their reflected metadata)
            template <typename T>
            void ranges(T& value, std::string_view prefix)
            {
                std::vector<reflection::clamped_field_t> fields;
                reflection::clamp_fields(reflection::ref_of(value), fields);
                for (reflection::clamped_field_t& f : fields)
                {
                    row_t& r = row(std::string(prefix) + f.path);
                    r.before = std::move(f.before);
                    r.after = std::move(f.after);
                    r.changed = f.changed;
                }
            }

            // a rule across fields, or a grid
            template <typename T>
            void fix(T& value, T valid, std::string_view path)
            {
                row_t& r = row(path);
                if (r.before.empty()) { r.before = fmt::format("{}", value); }
                if (value == valid)
                {
                    if (!r.changed) { r.after = r.before; }
                    return;
                }
                value = valid;
                r.after = fmt::format("{}", valid);
                r.changed = true;
            }

            void report() const
            {
                for (const row_t& r : rows)
                {
                    const auto at = std::ranges::find(g_reported, r.path);
                    if (!r.changed)
                    {
                        if (at != g_reported.end()) { g_reported.erase(at); }
                        continue;
                    }
                    if (at != g_reported.end()) { continue; }
                    TAU_LOG_WARN("SETTINGS", "{}: {} -> {}", r.path, r.before, r.after);
                    g_reported.push_back(r.path);
                }
            }
        };

        // every field within what its readers take: they use the values as given
        void sanitize(graphics_settings_t& s, bool report)
        {
            pass_t pass;
            pass.ranges(s, "");

            constexpr u32 MINMAX = TAU_SHADOW_MINMAX_TILE;
            shadow_settings_t& sh = s.shadows;
            pass.fix(sh.dir_light_resolution, (sh.dir_light_resolution + MINMAX / 2) / MINMAX * MINMAX,
                     "shadows.dir_light_resolution");
            pass.fix(sh.local_tile,
                     sh.local_tile >= 256   ? 256u
                     : sh.local_tile >= 128 ? 128u
                                            : 64u,
                     "shadows.local_tile");
            pass.fix(sh.local_resolution, sh.local_resolution / sh.local_tile * sh.local_tile,
                     "shadows.local_resolution");

            gi_settings_t& gi = s.gi;
            pass.fix(gi.cascades_per_frame, std::min(gi.cascades_per_frame, gi.cascades), "gi.cascades_per_frame");
            // the gather's pick cycles through 2x2 and 4x4 blocks only
            pass.fix(gi.gather_scale, std::bit_ceil(gi.gather_scale), "gi.gather_scale");
            // the ray's pixel cycles through Bayer orders: power-of-two blocks only
            pass.fix(s.reflections.scale, std::bit_ceil(s.reflections.scale), "reflections.scale");
            if (report) { pass.report(); }
        }

        void sanitize(render_debug_t& d, bool report)
        {
            pass_t pass;
            pass.ranges(d, "debug.");
            if (report) { pass.report(); }
        }

        // user <- --set
        void finish_debug()
        {
            sanitize(g_debug_user, false);
            g_debug = g_debug_user;
            for (const nlohmann::json& layer : g_set_debug_layers)
            {
                reflection_json::apply(reflection::ref_of(g_debug), layer);
            }
            sanitize(g_debug, true);
        }

        // preset <- user <- --set
        void finish()
        {
            graphics_settings_t value = g_preset_value;
            for (const reflection::leaf_t& leaf : settings_type().leaves)
            {
                if (contains(g_user_paths, leaf.path)) { copy_leaf(leaf, value, g_user); }
            }
            for (const nlohmann::json& layer : g_set_layers)
            {
                reflection_json::apply(reflection::ref_of(value), layer);
            }
            sanitize(value, true);
            if (!equal(value, g_settings)) { g_version++; }
            g_settings = value;
        }

        bool resolve()
        {
            graphics_settings_t value;
            const bool ok = apply_preset(value);
            g_preset_value = value;
            g_base = value;
            sanitize(g_base, false);
            finish();
            g_clean = g_clean && ok;
            return ok;
        }
    } // namespace

    bool take_arg(i32 argc, char** argv, i32& i, args_t& out)
    {
        const std::string_view arg = argv[i];
        if (arg.starts_with("--preset="))
        {
            out.preset = arg.substr(9);
            return true;
        }
        if (arg.starts_with("--set="))
        {
            out.overrides.emplace_back(arg.substr(6));
            return true;
        }
        if (arg == "--set" && i + 1 < argc)
        {
            out.overrides.emplace_back(argv[++i]);
            return true;
        }
        return false;
    }

    bool init(const args_t& args)
    {
        g_args_preset = args.preset;
        g_user_preset.clear();
        g_user = {};
        g_user_paths.clear();
        g_clean = parse_overrides(args.overrides);

        g_debug_user = {};
        finish_debug();

        g_table_path.clear();
        const bool ok = use_presets({});
        TAU_LOG_INFO("SETTINGS", "Preset '{}', {} override(s)", g_preset, args.overrides.size());
        return ok && g_clean;
    }

    bool use_presets(std::string_view table_path)
    {
        const std::string path(table_path.empty() ? ENGINE_PRESETS_PATH : table_path);
        if (path == g_table_path) { return true; }

        const asset_t<data_asset_t> previous = g_table;
        g_table = assets::pin(assets::load<data_asset_t>(path));
        if (previous) { assets::unpin(previous.handle); }
        g_table_path = path;

        const bool ok = resolve();
        if (g_table_path != ENGINE_PRESETS_PATH)
        {
            TAU_LOG_INFO("SETTINGS", "Preset table {}: preset '{}'", g_table_path, g_preset);
        }
        return ok;
    }

    void refresh()
    {
        const bool changed = std::ranges::any_of(g_watched, [](const watched_t& w)
                                                 { return w.handle && version_of(w.handle) != w.version; });
        if (changed) { resolve(); }
    }

    u32 version() { return g_version; }

    const graphics_settings_t& get() { return g_settings; }

    void set(const graphics_settings_t& value)
    {
        std::vector<u32> paths;
        for (const reflection::leaf_t& leaf : settings_type().leaves)
        {
            // what the command line pins stays as the user had it
            if (contains(g_pinned, leaf.path))
            {
                if (contains(g_user_paths, leaf.path)) { paths.push_back(leaf.path); }
                continue;
            }
            // a preference the user has stays, equal to the preset or not
            if (leaf_equal(leaf, value, g_base) && !(preference(leaf) && contains(g_user_paths, leaf.path)))
            {
                continue;
            }
            copy_leaf(leaf, g_user, value);
            paths.push_back(leaf.path);
        }
        sort_unique(paths);
        g_user_paths = std::move(paths);
        finish();
    }

    std::span<const u32> overrides() { return g_user_paths; }

    void reset_override(u32 path)
    {
        std::erase(g_user_paths, path);
        finish();
    }

    void reset_overrides()
    {
        g_user_paths.clear();
        finish();
    }

    std::span<const pin_t> pinned() { return g_pinned; }

    std::string save_user()
    {
        nlohmann::json values = nlohmann::json::object();
        encode_user(settings_type(), reinterpret_cast<const u8*>(&g_user), 0, values);
        nlohmann::json out = {
            {"values", std::move(values)}
        };
        if (!g_user_preset.empty()) { out["preset"] = g_user_preset; }
        return out.dump(4);
    }

    bool load_user(std::string_view text)
    {
        const nlohmann::json data = nlohmann::json::parse(text, nullptr, false);
        if (!data.is_object())
        {
            TAU_LOG_ERROR("SETTINGS", "User settings: not a JSON object, nothing taken");
            return false;
        }

        const auto preset = data.find("preset");
        g_user_preset = preset != data.end() && preset->is_string() ? preset->get<std::string>() : std::string{};
        if (!g_args_preset.empty() && g_user_preset != g_args_preset)
        {
            TAU_LOG_INFO("SETTINGS", "--preset={} over the user's '{}'", g_args_preset, g_user_preset);
        }

        // the user layer stays out of the preset's resolve: its values come from the file
        g_user_paths.clear();
        bool ok = resolve();

        graphics_settings_t value = g_preset_value;
        std::vector<u32> named;
        const auto values = data.find("values");
        if (values != data.end())
        {
            ok &= apply_layer(reflection::ref_of(value), *values, "User settings");
            named_paths(settings_type(), *values, 0, named);
            sort_unique(named);
        }
        for (const reflection::leaf_t& leaf : settings_type().leaves)
        {
            if (leaf_equal(leaf, value, g_preset_value) && !(preference(leaf) && contains(named, leaf.path)))
            {
                continue;
            }
            copy_leaf(leaf, g_user, value);
            g_user_paths.push_back(leaf.path);
        }
        sort_unique(g_user_paths);
        finish();
        return ok;
    }

    const render_debug_t& debug() { return g_debug; }

    void set_debug(const render_debug_t& value)
    {
        for (const reflection::leaf_t& leaf : debug_type().leaves)
        {
            if (!contains(g_debug_pinned, leaf.path)) { copy_leaf(leaf, g_debug_user, value); }
        }
        finish_debug();
    }

    std::span<const pin_t> debug_pinned() { return g_debug_pinned; }

    std::string save_debug()
    {
        static const render_debug_t defaults;
        return reflection_json::diff(reflection::cref_of(g_debug_user), reflection::cref_of(defaults)).dump(4);
    }

    bool load_debug(std::string_view text)
    {
        const nlohmann::json data = nlohmann::json::parse(text, nullptr, false);
        if (!data.is_object())
        {
            TAU_LOG_ERROR("SETTINGS", "Debug switches: not a JSON object, nothing taken");
            return false;
        }

        g_debug_user = {};
        const bool ok = apply_layer(reflection::ref_of(g_debug_user), data, "Debug switches");
        finish_debug();
        return ok;
    }

    view_settings_t for_view(view_level_e level)
    {
        view_settings_t v = {.level = level, .graphics = g_settings, .debug = g_debug};
        if (level == view_level_e::FULL) { return v; }
        graphics_settings_t& s = v.graphics;
        // no history
        if (s.aa.mode != aa_mode_e::OFF) { s.aa.mode = aa_mode_e::SMAA; }
        s.shadows.dir_light_maps = false;
        s.gi.enabled = false;
        s.reflections.rough_max = 0.0f;
        s.probes.enabled = false;
        s.volumetrics.enabled = false;
        return v;
    }

    std::span<const std::string> presets() { return g_names; }

    std::string_view preset() { return g_preset; }

    bool select_preset(std::string_view name)
    {
        if (std::ranges::find(g_names, name) == g_names.end())
        {
            TAU_LOG_ERROR("SETTINGS", "Unknown preset '{}'", name);
            return false;
        }
        g_args_preset.clear();
        g_user_preset = name;
        const std::vector<u32> preset_set = preset_paths();
        for (const reflection::leaf_t& leaf : settings_type().leaves)
        {
            if (contains(preset_set, leaf.path) && !preference(leaf)) { std::erase(g_user_paths, leaf.path); }
        }
        return resolve();
    }

    bool clean() { return g_clean; }
} // namespace tau::renderer::settings

namespace tau::reflection
{
    void reflect_graphics_settings(types_t& types)
    {
        structure<renderer::renderer_settings_t>(types, label("Renderer"))
            .field<&renderer::renderer_settings_t::vsync>(label("VSync"));

        enumeration<renderer::aa_mode_e>(types, tooltip("SMAA on the display image, TAA on the HDR"))
            .value<renderer::aa_mode_e::SMAA>(tooltip("SMAA 1x: geometric edges, no history"))
            .value<renderer::aa_mode_e::SMAA_T2X>(tooltip(
                "SMAA on two jittered frames, last frame's reprojected by the motion: sub-pixel detail as well"))
            .value<renderer::aa_mode_e::TAA>(tooltip("Temporal: a new sub-pixel position every frame, accumulated in a "
                                                     "history reprojected by the motion and clipped to the pixel's "
                                                     "neighbourhood"))
            .value<renderer::aa_mode_e::FSR3>(tooltip("AMD FSR 3.1's temporal resolve in TAA's place, upscaling "
                                                      "from the render scale"));
        structure<renderer::aa_settings_t>(types, label("Anti-Aliasing"))
            .field<&renderer::aa_settings_t::mode>(preference)
            .field<&renderer::aa_settings_t::render_scale>(
                range(0.25, 1.0),
                tooltip("FSR3: the render resolution per axis as a share of the output's (0.67 quality, 0.59 balanced, "
                        "0.5 performance). The other modes render at the output's"))
            .field<&renderer::aa_settings_t::sharpness>(
                range(0.0, 1.0), preference,
                tooltip("FSR3: RCAS sharpening after the upscale, 0 off, 1 the strongest (AMD's sharpness 0-1 spans "
                        "0.25-1). The other modes ignore it"));

        using shadows_t = renderer::shadow_settings_t;
        enumeration<renderer::dir_light_filter_e>(types, label("Directional Light Filter"),
                                                  tooltip("The directional light cascades' filter"))
            .value<renderer::dir_light_filter_e::PCF>(tooltip("5x5 texels in 9 taps, inline in the lighting"))
            .value<renderer::dir_light_filter_e::PCSS>(
                tooltip("Penumbrae from the directional light's size and its casters' distance, a ray where they are "
                        "finer than the cascades show; in passes of its own with a short history"));
        structure<shadows_t>(types, label("Shadows"))
            .field<&shadows_t::dir_light_maps>(
                label("Directional Light Cascades"),
                tooltip("The directional light's cascades. Off: one ray towards the directional light"))
            .field<&shadows_t::dir_light_resolution>(
                label("Directional Light Resolution"), range(TAU_SHADOW_MINMAX_TILE, 8192), units::TEXELS,
                tooltip("A cascade's side, in steps of 64"))
            .field<&shadows_t::distance_scale>(min(0.01), tooltip("Multiplies the scene's base shadow distance"))
            .field<&shadows_t::first_cascade>(
                label("First Cascade Reach"), min(0.5), units::METRES,
                tooltip(
                    "How far around the camera the sharpest cascade reaches at most; each further one twice as far, "
                    "up to the shadow distance"))
            .field<&shadows_t::lod_error_texels>(
                label("LOD Error"), min(0.0), units::TEXELS,
                tooltip("The coarsest level whose error stays below this many cascade texels. 0: level 0"))
            .field<&shadows_t::dir_light_filter>(label("Directional Light Filter"))
            .field<&shadows_t::region_cascades>(
                label("View Link Cascades"),
                tooltip("A view link's far side gets directional light cascades of its own, around its camera (an "
                        "atlas per far side on screen). Off: the view's, a ray outside them"))
            .field<&shadows_t::pcss_history>(label("PCSS History"), min(0.0), units::SECONDS,
                                             tooltip("PCSS: seconds of history per pixel. 0: this frame's taps only"))
            .field<&shadows_t::local_maps>(
                label("Local Light Maps"),
                tooltip("The local lights' atlas (cube faces, a spot's one face). Off: one ray per light and pixel"))
            .field<&shadows_t::local_resolution>(range(1024, 8192), units::TEXELS,
                                                 tooltip("The atlas side, a multiple of the local tile"))
            .field<&shadows_t::local_tile>(range(64, 256), units::TEXELS,
                                           tooltip("A face's side: 256, 128 or 64. A light takes 6 faces, a spot one"))
            .field<&shadows_t::local_face_budget>(
                range(0, TAU_LIGHT_SHADOW_MAX_FACES),
                tooltip("Faces rendered per frame at most: the rest wait (a moving light's shadow lags)"))
            .field<&shadows_t::sway_distance>(
                min(0.0), units::METRES,
                tooltip("Plants in the wind move their shadows up to here from the camera, further ones hold still"))
            .field<&shadows_t::untested_rays>(
                range(0, TAU_LIGHT_UNTESTED_RAYS_MAX),
                tooltip("Lights without atlas faces (more than it holds, or not rendered yet): a ray each for the "
                        "brightest this many per pixel, the rest scaled by the tested lights' visibility. 0: none"));

        using geometry_t = renderer::geometry_settings_t;
        structure<geometry_t>(types, label("Geometry"))
            .field<&geometry_t::lod_error_px>(
                label("LOD Error"), min(0.0), units::PIXELS,
                tooltip("The projected simplification error a level may have. 0: level 0"));

        using view_links_t = renderer::view_link_settings_t;
        structure<view_links_t>(types, label("View Links"))
            .field<&view_links_t::max_depth>(
                range(1, 4), tooltip("Links seen through links: 1 none. A surface past it shows its own material"))
            .field<&view_links_t::max_regions>(
                range(1, 16), tooltip("Regions per frame at most (each a cull, a prepass and a resolve): the nearest "
                                      "surfaces keep theirs, the rest show their own material"))
            .field<&view_links_t::region_grids>(
                tooltip("A region whose camera lies past the view's finest light grid cascade bins the lights, decals "
                        "and reflection probes around its own camera: the far side's cells as fine as the view's"));

        using lighting_t = renderer::lighting_settings_t;
        structure<lighting_t>(types, label("Lighting"))
            .field<&lighting_t::ambient_scale>(
                min(0.0), tooltip("The ambient with the GI off (diffuse and specular): the sky x this"))
            .field<&lighting_t::flicker>(
                range(0.0, 1.0), preference,
                tooltip("How strongly lamps flicker. 0: they burn evenly, for players who must avoid flashing lights"));

        using gi_t = renderer::gi_settings_t;
        enumeration<renderer::gi_occlusion_e>(types, tooltip("The screen GI's directional occlusion"))
            .value<renderer::gi_occlusion_e::HIGH>(tooltip("1/4 res, a slice per frame"))
            .value<renderer::gi_occlusion_e::VERY_HIGH>(tooltip("1/2 res, two slices per frame"));
        structure<gi_t>(types, label("GI"), tooltip("The GI's world side and its screen gather"))
            .field<&gi_t::enabled>(
                tooltip("Off: no world data (readers fall back to the sky's ambient), no screen side"))
            .field<&gi_t::spacing_scale>(label("Probe Spacing Scale"), min(0.01),
                                         tooltip("Multiplies the scene's probe spacing"))
            .field<&gi_t::probe_rays>(range(1, TAU_GI_PROBE_MAX_RAYS), tooltip("Rays per probe and update"))
            .field<&gi_t::cascades>(range(1, TAU_GI_CASCADES),
                                    tooltip("The finest cascades updated (the others keep no data)"))
            .field<&gi_t::cascades_per_frame>(
                range(1, TAU_GI_TRACE_SETS),
                tooltip("Cascade updates per frame, at most the cascades: cascade 0 every other update, the others in "
                        "turn"))
            .field<&gi_t::cache_budget>(
                range(1, TAU_GI_CACHE_MAX_BUDGET), logarithmic,
                tooltip("Radiance cache entries shaded per frame at most; over it the stalest go first"))
            .field<&gi_t::bounce_rays>(
                range(0, TAU_GI_BOUNCE_MAX_RAYS),
                tooltip(
                    "Rays per radiance cache shade for the light bounced off other surfaces. 0: the probes' "
                    "irradiance at the cell, cheaper, but it leaks into spaces smaller than the far probes' spacing"))
            .field<&gi_t::cache_shadowed_lights>(tooltip(
                "Lights per cache shade with a shadow test (the brightest), the rest scaled by their visibility"))
            .field<&gi_t::gather_scale>(
                range(1, 4),
                tooltip(
                    "The screen side: a gather ray per scale x scale pixel block (2: half res, 4: quarter). 1, 2 or "
                    "4"))
            .field<&gi_t::denoise_radius>(range(1, TAU_GI_DENOISE_MAX_RADIUS),
                                          tooltip("The gather's denoise radius in gather texels"))
            .field<&gi_t::denoise_settled>(
                range(0.25, 1.0),
                tooltip("The denoise's width in the world once a texel has history, as a share of a new texel's: "
                        "smaller keeps dark spaces beside bright ones darker, for a little more noise. 1: as wide"))
            .field<&gi_t::occlusion>(
                tooltip("The contact detail the GI's blur loses, on the diffuse GI and the specular's. Off: the "
                        "blurred GI, a near-field obscurance on the reflection probes only"))
            .field<&gi_t::boost_frames>(tooltip(
                "After a start or load, a cut of the main view, a full lighting change (and in a changed region "
                "for as long): probes and cache entries follow at once, easing back to their hysteresis over "
                "this many frames (a smaller lighting change: from lower down, fewer). 0: never"))
            .field<&gi_t::far_sides>(
                range(0, TAU_GI_ANCHORS - 1),
                tooltip("View links whose far side the cascades around the camera hold only coarser than the far "
                        "side's own camera would: that many (the nearest levels first) get a probe volume of their "
                        "own in front of their exit, traced as often as the finest cascade. 0: none"));

        using reflections_t = renderer::reflection_settings_t;
        enumeration<renderer::reflection_trace_e>(types, tooltip("How the reflections find their hits"))
            .value<renderer::reflection_trace_e::RAYS>(tooltip("Ray traced"))
            .value<renderer::reflection_trace_e::SSR>(tooltip(
                "Screen-space: marched through the depth, last frame's lit image at a hit, the specular ambient "
                "where the screen doesn't know (behind a thick object, off screen)"))
            .value<renderer::reflection_trace_e::HYBRID>(
                tooltip("Marched, then ray traced where the march found nothing"))
            .value<renderer::reflection_trace_e::AUTO>(
                tooltip("Rays where the device traces in hardware (every device of the minimum spec), else SSR"));
        structure<reflections_t>(
            types, label("Reflections"),
            tooltip("A GGX ray per scale x scale pixel block below the max roughness, resolved at full resolution "
                    "and blended over seconds. Independent of the GI (without it the hits take the sky's ambient)"))
            .field<&reflections_t::rough_max>(
                label("Max Roughness"), min(0.0),
                tooltip("Traced below this roughness, fading in over the top fade of the range. 0: off (the specular "
                        "ambient alone)"))
            .field<&reflections_t::metal_rough_max>(
                label("Max Roughness, Metals"), min(0.0),
                tooltip("The same for metals, which show little but what they reflect. Below Max Roughness: that one"))
            .field<&reflections_t::fade>(range(0.0, 1.0),
                                         tooltip("The top share of the roughness range the reflections fade in over"))
            .field<&reflections_t::trace>()
            .field<&reflections_t::scale>(range(1, 4), tooltip("A ray per scale x scale pixel block: 1, 2 or 4"))
            .field<&reflections_t::ssr_thickness>(label("SSR Thickness"), min(0.0),
                                                  tooltip("SSR's surface thickness: x the depth at the hit, + 5 cm"))
            .field<&reflections_t::resolve>(
                tooltip("Each pixel takes the rays around it as far as its lobe blurs. Off: its block's ray alone"))
            .field<&reflections_t::history>(
                min(0.0), units::SECONDS,
                tooltip("Seconds of history (256 frames at most), a second at least while the camera stands still and "
                        "nothing changes in the reflection. 0: this frame's rays alone"));

        using probes_t = renderer::reflection_probe_settings_t;
        structure<probes_t>(
            types, label("Reflection Probes"),
            tooltip("Captured at runtime from their capture points, one probe at a time in turn. Independent of the "
                    "GI (without it the hits take the sky's ambient and nothing refits them)"))
            .field<&probes_t::enabled>(
                tooltip("Probes replace the specular ambient where they cover. Off: none, no capture work (their cubes "
                        "freed)"))
            .field<&probes_t::faces_per_frame>(
                range(1, 6),
                tooltip("Cube faces captured per frame; the load fade-in (GI boost frames) raises it so every probe is "
                        "captured inside it"))
            .field<&probes_t::refresh_blend>(
                range(0.0, 1.0),
                tooltip("A refresh's blend into the last capture (replacing inside the fade-in, easing back). 0: no "
                        "refresh, only new and changed probes captured"))
            .field<&probes_t::rough_max>(
                label("Max Roughness"), min(0.0),
                tooltip("The probe term fades out over the 0.2 below this roughness (the specular ambient above)"))
            .field<&probes_t::refit_max>(label("Max Refit"), min(0.0), tooltip("The refit's ratio at most"));

        using volumetrics_t = renderer::volumetric_settings_t;
        enumeration<renderer::volumetric_pixel_e>(
            types, label("Volumetric Per Pixel"),
            tooltip("Which local lights scatter per pixel instead of in the froxels"))
            .value<renderer::volumetric_pixel_e::OFF>(tooltip("None: every light in the froxels"))
            .value<renderer::volumetric_pixel_e::OPTED_IN>(tooltip("The lights whose volumetric mode says so"))
            .value<renderer::volumetric_pixel_e::ALL>(
                tooltip("Every light (debugging, the froxels against the per-pixel "
                        "path)"));
        structure<volumetrics_t>(
            types, label("Volumetrics"),
            tooltip("Froxels around the main view wherever the scene has fog (the environment's height fog or a fog "
                    "volume), lit by the directional light, the local lights and the GI, blended over seconds"))
            .field<&volumetrics_t::enabled>(
                tooltip("Off: no fog drawn, its grid freed (the directional light still dims through the medium on "
                        "surfaces)"))
            .field<&volumetrics_t::columns>(
                range(16, 512),
                tooltip("The grid's columns at 16:9 (160: 160 x 90). Any other aspect keeps that cell count per slice, "
                        "split by the aspect (square 120 x 120, portrait 90 x 160), at most a cell per 4 px"))
            .field<&volumetrics_t::slices>(range(8, 256),
                                           tooltip("Depth slices, exponential from 0.5 m to the scene's fog distance"))
            .field<&volumetrics_t::distance_scale>(min(0.01), tooltip("Multiplies the scene's fog distance"))
            .field<&volumetrics_t::history>(
                min(0.0), units::SECONDS,
                tooltip("Seconds of history (the per-frame jitter converges in it, 50 frames at most). 0: this frame's "
                        "alone"))
            .field<&volumetrics_t::beyond>(
                label("Height Fog Beyond"),
                tooltip("The height fog past the grid's far end, analytically (unshadowed directional light, the sky's "
                        "ambient)"))
            .field<&volumetrics_t::light_transmittance>(
                label("Local Light Transmittance"),
                tooltip("The local lights dim through the medium between them and what they light (surfaces, glass, "
                        "the GI's and reflections' hits, the froxels), as the directional light does. Off: they reach "
                        "it undimmed"))
            .field<&volumetrics_t::smooth>(
                label("Smooth Lookup"),
                tooltip("The grid read with a cubic B-spline across the screen (no cell edges near lights). Off: one "
                        "linear tap"))
            .field<&volumetrics_t::per_pixel>(
                label("Per-Pixel Lights"),
                tooltip("The local lights scattering per pixel: the in-scatter along each pixel's ray through their "
                        "cones and spheres, shadowed, blended over the history"))
            .field<&volumetrics_t::per_pixel_samples>(
                label("Per-Pixel Samples"), range(1, 64),
                tooltip("Samples per light along each ray, every frame, at most (a ray passing through it: by the "
                        "angle its segment spans seen from the light)"))
            .field<&volumetrics_t::per_pixel_scale>(
                label("Per-Pixel Scale"), range(1, 4),
                tooltip(
                    "Pixels per evaluated texel along each axis (2: half res, read through a depth-aware upsample)"))
            .field<&volumetrics_t::dense_per_pixel>(
                tooltip("The dense fog volumes ray-marched per pixel. Off: the froxels take them"))
            .field<&volumetrics_t::dense_scale>(
                range(1, 4),
                tooltip("The march's pixels per texel along each axis (2: half res, read through a depth-aware "
                        "upsample)"))
            .field<&volumetrics_t::dense_steps>(
                range(4, 512),
                tooltip("Steps along a pixel's ray through the dense volumes at most (fewer where the voxels are "
                        "coarser)"))
            .field<&volumetrics_t::dense_light_grids>(
                range(0, TAU_FOG_DENSE_LIGHT_GRIDS),
                tooltip("Per dense volume, the local lights reaching it with a transmittance grid of their own (the "
                        "others: a short chord through its density)"))
            .field<&volumetrics_t::sim_rate>(
                label("Simulation Rate"), range(5.0, 120.0),
                tooltip("Steps a second of the simulated fog volumes, whatever the frame rate"))
            .field<&volumetrics_t::sim_iterations>(
                label("Simulation Iterations"), range(1, 64),
                tooltip("Pressure iterations per step: more, and the fog gives way sooner and swirls more"))
            .field<&volumetrics_t::sim_cell_scale>(
                label("Simulation Cell Scale"), range(0.5, 4.0),
                tooltip("Multiplies the simulated volumes' cell size (2: an eighth of the cells). They start over "
                        "when it changes"))
            .field<&volumetrics_t::sim_voxel_scale>(label("Simulation Voxel Scale"), range(0.5, 4.0),
                                                    tooltip("Multiplies the voxel size their density is drawn with"))
            .field<&volumetrics_t::sim_distance>(
                label("Simulation Distance"), min(0.0), units::METRES,
                tooltip("A simulated volume farther than this from the camera stands still"));

        using particles_t = renderer::particle_settings_t;
        structure<particles_t>(types, label("Particles"))
            .field<&particles_t::half_resolution>(
                tooltip("Large smoke at half resolution, several times as fast where it fills the view. Off: every "
                        "sprite at the image's own"));

        using post_t = renderer::post_settings_t;
        structure<post_t>(types, label("Post"))
            .field<&post_t::bloom>(preference,
                                   tooltip("The glow around bright lights, where the view's profile has one"));

        using memory_t = renderer::memory_settings_t;
        structure<memory_t>(types, label("Memory"))
            .field<&memory_t::budget_mb>(
                label("Budget"), min(0), units::MEGABYTES,
                tooltip("The GPU memory this level aims to stay in (every allocation: assets, render targets, "
                        "upload). Shown against the use in the profiler, not enforced. 0: none"));

        data_type<renderer::graphics_settings_t>(types, partial)
            .field<&renderer::graphics_settings_t::renderer>()
            .field<&renderer::graphics_settings_t::aa>(label("Anti-Aliasing"))
            .field<&renderer::graphics_settings_t::shadows>()
            .field<&renderer::graphics_settings_t::geometry>()
            .field<&renderer::graphics_settings_t::view_links>()
            .field<&renderer::graphics_settings_t::lighting>()
            .field<&renderer::graphics_settings_t::gi>()
            .field<&renderer::graphics_settings_t::reflections>()
            .field<&renderer::graphics_settings_t::probes>(label("Reflection Probes"))
            .field<&renderer::graphics_settings_t::volumetrics>()
            .field<&renderer::graphics_settings_t::particles>()
            .field<&renderer::graphics_settings_t::post>()
            .field<&renderer::graphics_settings_t::memory>();

        using lighting_debug_t = renderer::lighting_debug_t;
        structure<lighting_debug_t>(types, label("Lighting Debug"))
            .field<&lighting_debug_t::dir_light>(label("Directional Light"),
                                                 tooltip("Off drops the directional light (the sky stays)"))
            .field<&lighting_debug_t::local_lights>(tooltip("Off leaves only the directional light, sky and emission"))
            .field<&lighting_debug_t::light_grid_culling>(
                tooltip("Off: the light grid lists every light in every cell, up to its cap (checks its culling)"))
            .field<&lighting_debug_t::decal_lights>(
                tooltip("Off leaves emissive decals' emission without its area light"))
            .field<&lighting_debug_t::transparency>(tooltip("Off skips the transparent domain"))
            .field<&lighting_debug_t::particles>(tooltip("Off: the particles are simulated but not drawn"));

        using gi_debug_t = renderer::gi_debug_t;
        structure<gi_debug_t>(types, label("GI Debug"))
            .field<&gi_debug_t::cache_bounce>(
                tooltip("The cache shading adds the light bounced off other surfaces (multi-bounce). Off: direct light "
                        "only"))
            .field<&gi_debug_t::screen_cells>(
                tooltip("The main view's gather rays that find no radiance cache cell, or an old one, have it shaded "
                        "next frame (with bounce rays). Off: only the probes' rays keep cells"))
            .field<&gi_debug_t::freeze>(tooltip("The cascades, their schedule and the cache stay as they are"))
            .field<&gi_debug_t::surface>(
                label("Surface GI"),
                tooltip("Off: surfaces take no GI and no ambient (the world side keeps running for the fog's light)"))
            .field<&gi_debug_t::overlay_probes>(
                tooltip("An overlay on the main view: the probes (dimmed until traced, grey when buried)"))
            .field<&gi_debug_t::overlay_hits>(
                tooltip("Of every 16th probe of the set traced last, the ray hits (green front face, red back face)"))
            .field<&gi_debug_t::overlay_misses>(
                tooltip("Of every 16th probe of the set traced last, the rays that missed"))
            .field<&gi_debug_t::overlay_cascade>(range(-1, static_cast<i32>(TAU_GI_CASCADES) - 1),
                                                 tooltip("The probes' cascade shown. -1: all"));

        using reflection_debug_t = renderer::reflection_debug_t;
        structure<reflection_debug_t>(types, label("Reflections Debug"))
            .field<&reflection_debug_t::screen>(label("Read Screen"),
                                                tooltip("Off: hits never read last frame's image (shaded instead)"));

        using probe_debug_t = renderer::reflection_probe_debug_t;
        structure<probe_debug_t>(types, label("Reflection Probes Debug"))
            .field<&probe_debug_t::refit>(tooltip("Off: no refit by the pixel's ambient over the probe's irradiance"))
            .field<&probe_debug_t::box>(label("Box Projection"), tooltip("Off: no box projection"))
            .field<&probe_debug_t::specular_occlusion>(tooltip("Off: no specular occlusion on the probe term"));

        using volumetric_debug_t = renderer::volumetric_debug_t;
        structure<volumetric_debug_t>(types, label("Volumetrics Debug"))
            .field<&volumetric_debug_t::dir_light>(
                label("Directional Light Scatter"),
                tooltip("Off: the directional light scatters nothing (the fog still absorbs)"))
            .field<&volumetric_debug_t::local_lights>(
                label("Local Light Scatter"), tooltip("Off: the local lights scatter nothing (the fog still absorbs)"))
            .field<&volumetric_debug_t::gi>(label("GI Scatter"),
                                            tooltip("Off: the GI scatters nothing (the fog still absorbs)"))
            .field<&volumetric_debug_t::gi_rays>(label("Fog on GI Rays"),
                                                 tooltip("Off: the GI's rays pass the fog untouched"))
            .field<&volumetric_debug_t::dense_animate>(
                tooltip("The dense volumes' wind and evolution run, the simulated fog moves. Off: both stay as they "
                        "are (a still image the path tracer can converge on)"));

        using geometry_debug_t = renderer::geometry_debug_t;
        structure<geometry_debug_t>(types, label("Geometry Debug"))
            .field<&geometry_debug_t::forced_lod>(label("Forced LOD"), min(-1),
                                                  tooltip("This level everywhere. -1: off"))
            .field<&geometry_debug_t::occlusion>()
            .field<&geometry_debug_t::cone_culling>()
            .field<&geometry_debug_t::freeze>(label("Freeze Culling"),
                                              tooltip("The cull camera, Hi-Z and levels stay as they are"));

        using path_trace_t = renderer::path_trace_settings_t;
        enumeration<renderer::path_trace_mode_e>(types, tooltip("The path tracer's estimator"))
            .value<renderer::path_trace_mode_e::FULL>(tooltip("Lambert + GGX, normal maps"))
            .value<renderer::path_trace_mode_e::DIFFUSE>(tooltip("Lambert only, metals black"))
            .value<renderer::path_trace_mode_e::INDIRECT>(
                tooltip("DIFFUSE without emission or light at the first event: the light that scattered at least once, "
                        "by the full BRDF past that event (what the GI gathers)"))
            .value<renderer::path_trace_mode_e::IRRADIANCE>(
                tooltip("INDIRECT on a white first hit, sky pixels black: E / pi there"))
            .value<renderer::path_trace_mode_e::DIRECT>(tooltip(
                "FULL's first event only (a surface's emission, directional light and lights, or a fog collision's; "
                "the sky behind it): the raster's direct terms at ambient 0, its fog without the GI scatter"));
        structure<path_trace_t>(types, label("Path Tracer"),
                                tooltip("The ground-truth path tracer (the debug view Path traced)"))
            .field<&path_trace_t::bounces>(tooltip("After the camera ray; Russian roulette from the second"))
            .field<&path_trace_t::max_samples>(min(1), tooltip("Samples per pixel, then it stops"))
            .field<&path_trace_t::seed>(tooltip("Another seed: an independent image (noise estimates)"))
            .field<&path_trace_t::mode>()
            .field<&path_trace_t::glass_shadows>(
                tooltip("Shadow rays through glass take its transmission (exact for thin glass). Off: they pass it, as "
                        "the raster's shadows do"))
            .field<&path_trace_t::split>(
                tooltip("A frame traces 1 / split of the pixels, each its own sample sequence: "
                        "the image at a sample count does not depend on it. 0: as many as "
                        "Frame Ms fits"))
            .field<&path_trace_t::frame_ms>(min(1.0f),
                                            tooltip("Split 0: the trace's GPU time a frame aims for (a frame stuck on "
                                                    "the GPU for 2 s makes Windows reset the device)"));

        using debug_t = renderer::render_debug_t;
        structure<debug_t>(types, tooltip("Switches for looking into the renderer, not a preset's or a player's"))
            .field<&debug_t::lighting>()
            .field<&debug_t::gi>()
            .field<&debug_t::reflections>()
            .field<&debug_t::probes>(label("Reflection Probes"))
            .field<&debug_t::volumetrics>()
            .field<&debug_t::geometry>()
            .field<&debug_t::pt>(label("Path Tracer"));

        structure<renderer::graphics_preset_ref_t>(types, label("Graphics Preset"))
            .field<&renderer::graphics_preset_ref_t::name>()
            .field<&renderer::graphics_preset_ref_t::layers>(
                tooltip("Partial graphics settings over the struct defaults, in order (a later one wins)"));
        data_type<renderer::graphics_presets_t>(types)
            .field<&renderer::graphics_presets_t::presets>()
            .field<&renderer::graphics_presets_t::default_preset>()
            .field<&renderer::graphics_presets_t::compat_default_preset>();
    }
} // namespace tau::reflection
