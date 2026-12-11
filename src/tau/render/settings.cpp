#include "tau/render/settings.h"

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/components/reflect.h"
#include "tau/log.h"
#include "tau/reflection.h"
#include "tau/reflection_json.h"
#include "tau/rhi/shader_shared.h"

#include "json/json.hpp"
#include <algorithm>
#include <bit>
#include <limits>

namespace tau::renderer
{
    struct graphics_preset_ref_t
    {
        std::string name;
        data_ref_t<graphics_settings_t> layer;
    };

    struct graphics_presets_t
    {
        std::vector<graphics_preset_ref_t> presets;
        std::string default_preset = "high";
    };
} // namespace tau::renderer

namespace tau::renderer::settings
{
    namespace
    {
        asset_t<data_asset_t> g_table;
        // what the last resolve read, a change resolves again
        u32_t g_table_version = 0;
        u32_t g_layer_version = 0;
        asset_handle_t g_layer;

        std::vector<std::string> g_names;
        graphics_settings_t g_settings;
        render_debug_t g_debug;
        std::string g_preset;
        std::vector<std::string> g_overrides;
        bool g_clean = true;
        // fields logged out of range, quiet until they are valid again
        std::vector<std::string_view> g_reported;

        u32_t version_of(asset_handle_t handle)
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
            return asset ? asset->version : 0;
        }

        // "shadows.split_lambda=0.5" -> {"shadows": {"split_lambda": 0.5}}
        // the value is JSON when it parses, a string otherwise (enum names)
        bool override_layer(std::string_view text, nlohmann::json& out)
        {
            const std::size_t eq = text.find('=');
            if (eq == std::string_view::npos || eq == 0 || eq + 1 == text.size()) { return false; }

            const std::string_view path = text.substr(0, eq);
            const std::string value_text(text.substr(eq + 1));

            nlohmann::json value = nlohmann::json::parse(value_text, nullptr, false);
            if (value.is_discarded()) { value = value_text; }

            out = nlohmann::json::object();
            nlohmann::json* at = &out;
            std::size_t start = 0;
            while (true)
            {
                const std::size_t dot = path.find('.', start);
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

        bool apply_layer(reflection::any_t& value, const nlohmann::json& layer, std::string_view source)
        {
            std::vector<std::string> rejected;
            reflection_json::apply(value, layer, &rejected);
            for (const std::string& r : rejected) { TAU_LOG_ERROR("SETTINGS", "{}: rejected {}", source, r); }
            return rejected.empty();
        }

        // a preset applies only the fields its file sets
        bool apply_preset(graphics_settings_t& value)
        {
            const graphics_presets_t* table = data::get<graphics_presets_t>(g_table);
            g_table_version = version_of(g_table);
            g_layer = {};
            g_layer_version = 0;
            g_names.clear();
            if (table == nullptr)
            {
                TAU_LOG_ERROR("SETTINGS", "No preset table at {}, using the struct defaults", PRESETS_PATH);
                return false;
            }

            for (const graphics_preset_ref_t& row : table->presets) { g_names.push_back(row.name); }
            if (g_preset.empty()) { g_preset = table->default_preset; }

            auto row = std::ranges::find(table->presets, g_preset, &graphics_preset_ref_t::name);
            bool ok = true;
            if (row == table->presets.end())
            {
                TAU_LOG_ERROR("SETTINGS", "Unknown preset '{}', using '{}'", g_preset, table->default_preset);
                g_preset = table->default_preset;
                row = std::ranges::find(table->presets, g_preset, &graphics_preset_ref_t::name);
                ok = false;
                if (row == table->presets.end()) { return false; }
            }

            g_layer = row->layer.handle;
            g_layer_version = version_of(g_layer);
            const data_asset_t* layer = assets::get(asset_t<data_asset_t>{g_layer});
            if (layer == nullptr || layer->type_hash != reflection::type_hash<graphics_settings_t>())
            {
                TAU_LOG_ERROR("SETTINGS", "Preset '{}' names no graphics settings asset", g_preset);
                return false;
            }
            return data::decode(layer->type_hash, &value, layer->fields, assets::path_of(g_layer)) && ok;
        }

        // NaN -> lo
        template <typename T>
        T clamped(T v, T lo, T hi = std::numeric_limits<T>::max())
        { return !(v >= lo) ? lo : !(v <= hi) ? hi : v; }

        template <typename T>
        void fix(T& value, T valid, std::string_view path)
        {
            const auto at = std::ranges::find(g_reported, path);
            if (value == valid)
            {
                if (at != g_reported.end()) { g_reported.erase(at); }
                return;
            }
            if (at == g_reported.end())
            {
                TAU_LOG_WARN("SETTINGS", "{}: {} -> {}", path, value, valid);
                g_reported.push_back(path);
            }
            value = valid;
        }

        // every field within what its readers take: they use the values as given
        void sanitize(graphics_settings_t& s)
        {
            constexpr u32_t MINMAX = TAU_SHADOW_MINMAX_TILE;
            constexpr f32 MIN_SCALE = 0.01f;

            // 8192: the atlas (twice that) fits the minimum spec's 16384
            shadow_settings_t& sh = s.shadows;
            fix(sh.dir_light_resolution,
                (clamped(sh.dir_light_resolution, MINMAX, 8192u) + MINMAX / 2) / MINMAX * MINMAX,
                "shadows.dir_light_resolution");
            fix(sh.distance_scale, clamped(sh.distance_scale, MIN_SCALE), "shadows.distance_scale");
            fix(sh.split_lambda, clamped(sh.split_lambda, 0.0f, 1.0f), "shadows.split_lambda");
            fix(sh.lod_error_texels, clamped(sh.lod_error_texels, 0.0f), "shadows.lod_error_texels");
            fix(sh.contact_length, clamped(sh.contact_length, 0.0f), "shadows.contact_length");
            fix(sh.pcss_history, clamped(sh.pcss_history, 0.0f), "shadows.pcss_history");
            fix(sh.local_tile, sh.local_tile >= 256 ? 256u : sh.local_tile >= 128 ? 128u : 64u, "shadows.local_tile");
            fix(sh.local_resolution, clamped(sh.local_resolution, 1024u, 8192u) / sh.local_tile * sh.local_tile,
                "shadows.local_resolution");
            fix(sh.local_face_budget, clamped(sh.local_face_budget, 0u, TAU_LIGHT_SHADOW_MAX_FACES),
                "shadows.local_face_budget");

            fix(s.geometry.lod_error_px, clamped(s.geometry.lod_error_px, 0.0f), "geometry.lod_error_px");
            fix(s.lighting.ambient_scale, clamped(s.lighting.ambient_scale, 0.0f), "lighting.ambient_scale");

            gi_settings_t& gi = s.gi;
            fix(gi.spacing_scale, clamped(gi.spacing_scale, MIN_SCALE), "gi.spacing_scale");
            fix(gi.probe_rays, clamped(gi.probe_rays, 1u, TAU_GI_PROBE_MAX_RAYS), "gi.probe_rays");
            fix(gi.cascades, clamped(gi.cascades, 1u, TAU_GI_CASCADES), "gi.cascades");
            fix(gi.cascades_per_frame, clamped(gi.cascades_per_frame, 1u, std::min(TAU_GI_TRACE_SETS, gi.cascades)),
                "gi.cascades_per_frame");
            fix(gi.cache_budget, clamped(gi.cache_budget, 1u, TAU_GI_CACHE_MAX_BUDGET), "gi.cache_budget");
            // the gather's pick cycles through 2x2 and 4x4 blocks only
            fix(gi.gather_scale, std::bit_ceil(clamped(gi.gather_scale, 1u, 4u)), "gi.gather_scale");
            fix(gi.denoise_radius, clamped(gi.denoise_radius, 1u, TAU_GI_DENOISE_MAX_RADIUS), "gi.denoise_radius");

            reflection_settings_t& r = s.reflections;
            fix(r.rough_max, clamped(r.rough_max, 0.0f), "reflections.rough_max");
            fix(r.fade, clamped(r.fade, 0.0f, 1.0f), "reflections.fade");
            // the ray's pixel cycles through Bayer orders: power-of-two blocks only
            fix(r.scale, std::bit_ceil(clamped(r.scale, 1u, 4u)), "reflections.scale");
            fix(r.ssr_thickness, clamped(r.ssr_thickness, 0.0f), "reflections.ssr_thickness");
            fix(r.history, clamped(r.history, 0.0f), "reflections.history");

            reflection_probe_settings_t& p = s.probes;
            fix(p.faces_per_frame, clamped(p.faces_per_frame, 1u, 6u), "probes.faces_per_frame");
            fix(p.refresh_blend, clamped(p.refresh_blend, 0.0f, 1.0f), "probes.refresh_blend");
            fix(p.rough_max, clamped(p.rough_max, 0.0f), "probes.rough_max");
            fix(p.refit_max, clamped(p.refit_max, 0.0f), "probes.refit_max");

            volumetric_settings_t& v = s.volumetrics;
            fix(v.columns, clamped(v.columns, 16u, 512u), "volumetrics.columns");
            fix(v.slices, clamped(v.slices, 8u, 256u), "volumetrics.slices");
            fix(v.distance_scale, clamped(v.distance_scale, MIN_SCALE), "volumetrics.distance_scale");
            fix(v.history, clamped(v.history, 0.0f), "volumetrics.history");
            fix(v.near_taps, clamped(v.near_taps, 1u, 32u), "volumetrics.near_taps");
            fix(v.per_pixel_samples, clamped(v.per_pixel_samples, 1u, 64u), "volumetrics.per_pixel_samples");
            fix(v.per_pixel_scale, clamped(v.per_pixel_scale, 1u, 4u), "volumetrics.per_pixel_scale");
            fix(v.dense_scale, clamped(v.dense_scale, 1u, 4u), "volumetrics.dense_scale");
            fix(v.dense_steps, clamped(v.dense_steps, 4u, 512u), "volumetrics.dense_steps");
            fix(v.dense_light_grids, clamped(v.dense_light_grids, 0u, TAU_FOG_DENSE_LIGHT_GRIDS),
                "volumetrics.dense_light_grids");
        }

        void sanitize(render_debug_t& d)
        {
            fix(d.geometry.forced_lod, clamped(d.geometry.forced_lod, -1), "debug.geometry.forced_lod");
            fix(d.gi.overlay_cascade, clamped(d.gi.overlay_cascade, -1, static_cast<i32>(TAU_GI_CASCADES) - 1),
                "debug.gi.overlay_cascade");
            fix(d.pt.max_samples, clamped(d.pt.max_samples, 1u), "debug.pt.max_samples");
        }

        constexpr std::string_view DEBUG_PREFIX = "debug.";

        // the command line's overrides of one layer (debug: those under debug., the prefix dropped)
        template <typename T>
        bool apply_overrides(T& out, bool debug)
        {
            bool ok = true;
            reflection::any_t value{std::in_place_type<T>, out};
            for (const std::string& text : g_overrides)
            {
                if (std::string_view(text).starts_with(DEBUG_PREFIX) != debug) { continue; }
                nlohmann::json layer;
                if (!override_layer(std::string_view(text).substr(debug ? DEBUG_PREFIX.size() : 0), layer))
                {
                    TAU_LOG_ERROR("SETTINGS", "--set {}: expected struct.field=value", text);
                    ok = false;
                    continue;
                }
                ok &= apply_layer(value, layer, "--set " + text);
            }
            out = value.cast<T>();
            return ok;
        }

        bool resolve()
        {
            graphics_settings_t resolved;
            bool ok = apply_preset(resolved);
            ok &= apply_overrides(resolved, false);
            g_settings = resolved;
            sanitize(g_settings);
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
        g_table = assets::pin(assets::load<data_asset_t>(PRESETS_PATH));
        g_preset = args.preset;
        g_overrides = args.overrides;
        g_debug = {};
        const bool debug_ok = apply_overrides(g_debug, true);
        sanitize(g_debug);
        g_clean = debug_ok;
        const bool ok = resolve() && debug_ok;
        TAU_LOG_INFO("SETTINGS", "Preset '{}', {} override(s)", g_preset, g_overrides.size());
        return ok;
    }

    const graphics_settings_t& get() { return g_settings; }

    void set(const graphics_settings_t& value)
    {
        g_settings = value;
        sanitize(g_settings);
    }

    const render_debug_t& debug() { return g_debug; }

    void set(const render_debug_t& value)
    {
        g_debug = value;
        sanitize(g_debug);
    }

    view_settings_t for_view(view_level_e level)
    {
        view_settings_t v = {.level = level, .graphics = g_settings, .debug = g_debug};
        if (level == view_level_e::FULL) { return v; }
        graphics_settings_t& s = v.graphics;
        s.aa.mode = aa_mode_e::OFF;
        s.shadows.dir_light_maps = false;
        s.shadows.contact_length = 0.0f;
        s.gi.enabled = false;
        s.reflections.rough_max = 0.0f;
        s.probes.enabled = false;
        s.volumetrics.enabled = false;
        return v;
    }

    void refresh()
    {
        if (version_of(g_table) != g_table_version || (g_layer && version_of(g_layer) != g_layer_version))
        {
            resolve();
        }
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
        g_preset = name;
        return resolve();
    }

    bool clean() { return g_clean; }
} // namespace tau::renderer::settings

namespace tau::reflection
{
    void reflect_graphics_settings(ctx_t& ctx)
    {
        structure<renderer::renderer_settings_t>(ctx, "Renderer").field<&renderer::renderer_settings_t::vsync>("VSync");

        enumeration<renderer::aa_mode_e>(ctx, "AA Mode");
        structure<renderer::aa_settings_t>(ctx, "Anti-Aliasing").field<&renderer::aa_settings_t::mode>("Mode");

        using shadows_t = renderer::shadow_settings_t;
        enumeration<renderer::dir_light_filter_e>(ctx, "Directional Light Filter");
        structure<shadows_t>(ctx, "Shadows")
            .field<&shadows_t::dir_light_maps>("Directional Light Cascades")
            .field<&shadows_t::dir_light_resolution>("Directional Light Resolution")
            .field<&shadows_t::distance_scale>("Distance Scale")
            .field<&shadows_t::split_lambda>("Split Lambda")
            .field<&shadows_t::lod_error_texels>("LOD Error (texels)")
            .field<&shadows_t::contact_length>("Contact Length")
            .field<&shadows_t::dir_light_filter>("Directional Light Filter")
            .field<&shadows_t::pcss_history>("PCSS History (s)")
            .field<&shadows_t::pcss_spatial>("PCSS Spatial")
            .field<&shadows_t::local_maps>("Local Light Maps")
            .field<&shadows_t::local_resolution>("Local Resolution")
            .field<&shadows_t::local_tile>("Local Tile")
            .field<&shadows_t::local_face_budget>("Local Face Budget");

        using geometry_t = renderer::geometry_settings_t;
        structure<geometry_t>(ctx, "Geometry").field<&geometry_t::lod_error_px>("LOD Error (px)");

        using lighting_t = renderer::lighting_settings_t;
        structure<lighting_t>(ctx, "Lighting").field<&lighting_t::ambient_scale>("Ambient Scale");

        using gi_t = renderer::gi_settings_t;
        enumeration<renderer::gi_occlusion_e>(ctx, "GI Occlusion");
        structure<gi_t>(ctx, "GI")
            .field<&gi_t::enabled>("Enabled")
            .field<&gi_t::spacing_scale>("Probe Spacing Scale")
            .field<&gi_t::probe_rays>("Probe Rays")
            .field<&gi_t::cascades>("Cascades")
            .field<&gi_t::cascades_per_frame>("Cascades per Frame")
            .field<&gi_t::cache_budget>("Cache Budget")
            .field<&gi_t::cache_shadowed_lights>("Cache Shadowed Lights")
            .field<&gi_t::gather_scale>("Gather Scale")
            .field<&gi_t::denoise_radius>("Denoise Radius")
            .field<&gi_t::occlusion>("Occlusion")
            .field<&gi_t::boost_frames>("Boost Frames");

        using reflections_t = renderer::reflection_settings_t;
        enumeration<renderer::reflection_trace_e>(ctx, "Reflection Trace");
        structure<reflections_t>(ctx, "Reflections")
            .field<&reflections_t::rough_max>("Max Roughness")
            .field<&reflections_t::fade>("Fade")
            .field<&reflections_t::trace>("Trace")
            .field<&reflections_t::scale>("Scale")
            .field<&reflections_t::ssr_thickness>("SSR Thickness")
            .field<&reflections_t::resolve>("Resolve")
            .field<&reflections_t::history>("History (s)");

        using probes_t = renderer::reflection_probe_settings_t;
        structure<probes_t>(ctx, "Reflection Probes")
            .field<&probes_t::enabled>("Enabled")
            .field<&probes_t::faces_per_frame>("Faces Per Frame")
            .field<&probes_t::refresh_blend>("Refresh Blend")
            .field<&probes_t::rough_max>("Max Roughness")
            .field<&probes_t::refit_max>("Max Refit");

        using volumetrics_t = renderer::volumetric_settings_t;
        enumeration<renderer::volumetric_pixel_e>(ctx, "Volumetric Per Pixel");
        structure<volumetrics_t>(ctx, "Volumetrics")
            .field<&volumetrics_t::enabled>("Enabled")
            .field<&volumetrics_t::columns>("Columns")
            .field<&volumetrics_t::slices>("Slices")
            .field<&volumetrics_t::distance_scale>("Distance Scale")
            .field<&volumetrics_t::history>("History (s)")
            .field<&volumetrics_t::beyond>("Height Fog Beyond")
            .field<&volumetrics_t::light_transmittance>("Local Light Transmittance")
            .field<&volumetrics_t::smooth>("Smooth Lookup")
            .field<&volumetrics_t::near_taps>("Near Light Taps")
            .field<&volumetrics_t::per_pixel>("Per-Pixel Lights")
            .field<&volumetrics_t::per_pixel_samples>("Per-Pixel Samples")
            .field<&volumetrics_t::per_pixel_scale>("Per-Pixel Scale")
            .field<&volumetrics_t::dense_per_pixel>("Dense Per Pixel")
            .field<&volumetrics_t::dense_scale>("Dense Scale")
            .field<&volumetrics_t::dense_steps>("Dense Steps")
            .field<&volumetrics_t::dense_light_grids>("Dense Light Grids");

        data_type<renderer::graphics_settings_t>(ctx, "Graphics Settings")
            .partial()
            .field<&renderer::graphics_settings_t::renderer>("Renderer")
            .field<&renderer::graphics_settings_t::aa>("Anti-Aliasing")
            .field<&renderer::graphics_settings_t::shadows>("Shadows")
            .field<&renderer::graphics_settings_t::geometry>("Geometry")
            .field<&renderer::graphics_settings_t::lighting>("Lighting")
            .field<&renderer::graphics_settings_t::gi>("GI")
            .field<&renderer::graphics_settings_t::reflections>("Reflections")
            .field<&renderer::graphics_settings_t::probes>("Reflection Probes")
            .field<&renderer::graphics_settings_t::volumetrics>("Volumetrics");

        using lighting_debug_t = renderer::lighting_debug_t;
        structure<lighting_debug_t>(ctx, "Lighting Debug")
            .field<&lighting_debug_t::dir_light>("Directional Light")
            .field<&lighting_debug_t::local_lights>("Local Lights")
            .field<&lighting_debug_t::light_grid_culling>("Light Grid Culling")
            .field<&lighting_debug_t::decal_lights>("Decal Lights")
            .field<&lighting_debug_t::transparency>("Transparency");

        using gi_debug_t = renderer::gi_debug_t;
        structure<gi_debug_t>(ctx, "GI Debug")
            .field<&gi_debug_t::cache_bounce>("Cache Bounce")
            .field<&gi_debug_t::freeze>("Freeze")
            .field<&gi_debug_t::surface>("Surface GI")
            .field<&gi_debug_t::overlay_probes>("Overlay Probes")
            .field<&gi_debug_t::overlay_hits>("Overlay Hits")
            .field<&gi_debug_t::overlay_misses>("Overlay Misses")
            .field<&gi_debug_t::overlay_cascade>("Overlay Cascade");

        using reflection_debug_t = renderer::reflection_debug_t;
        structure<reflection_debug_t>(ctx, "Reflections Debug")
            .field<&reflection_debug_t::cache>("Read Cache")
            .field<&reflection_debug_t::screen>("Read Screen");

        using probe_debug_t = renderer::reflection_probe_debug_t;
        structure<probe_debug_t>(ctx, "Reflection Probes Debug")
            .field<&probe_debug_t::refit>("Refit")
            .field<&probe_debug_t::box>("Box Projection")
            .field<&probe_debug_t::specular_occlusion>("Specular Occlusion");

        using volumetric_debug_t = renderer::volumetric_debug_t;
        structure<volumetric_debug_t>(ctx, "Volumetrics Debug")
            .field<&volumetric_debug_t::dir_light>("Directional Light Scatter")
            .field<&volumetric_debug_t::local_lights>("Local Light Scatter")
            .field<&volumetric_debug_t::gi>("GI Scatter")
            .field<&volumetric_debug_t::gi_rays>("Fog on GI Rays")
            .field<&volumetric_debug_t::dense_animate>("Dense Animate");

        using geometry_debug_t = renderer::geometry_debug_t;
        structure<geometry_debug_t>(ctx, "Geometry Debug")
            .field<&geometry_debug_t::forced_lod>("Forced LOD")
            .field<&geometry_debug_t::occlusion>("Occlusion")
            .field<&geometry_debug_t::cone_culling>("Cone Culling")
            .field<&geometry_debug_t::freeze>("Freeze Culling");

        using path_trace_t = renderer::path_trace_settings_t;
        enumeration<renderer::path_trace_mode_e>(ctx, "Path Trace Mode");
        structure<path_trace_t>(ctx, "Path Tracer")
            .field<&path_trace_t::bounces>("Bounces")
            .field<&path_trace_t::max_samples>("Max Samples")
            .field<&path_trace_t::seed>("Seed")
            .field<&path_trace_t::mode>("Mode")
            .field<&path_trace_t::glass_shadows>("Glass Shadows");

        using debug_t = renderer::render_debug_t;
        structure<debug_t>(ctx, "Render Debug")
            .field<&debug_t::lighting>("Lighting")
            .field<&debug_t::gi>("GI")
            .field<&debug_t::reflections>("Reflections")
            .field<&debug_t::probes>("Reflection Probes")
            .field<&debug_t::volumetrics>("Volumetrics")
            .field<&debug_t::geometry>("Geometry")
            .field<&debug_t::pt>("Path Tracer");

        structure<renderer::graphics_preset_ref_t>(ctx, "Graphics Preset")
            .field<&renderer::graphics_preset_ref_t::name>("Name")
            .field<&renderer::graphics_preset_ref_t::layer>("Layer");
        data_type<renderer::graphics_presets_t>(ctx, "Graphics Presets")
            .field<&renderer::graphics_presets_t::presets>("Presets")
            .field<&renderer::graphics_presets_t::default_preset>("Default Preset");
    }
} // namespace tau::reflection
