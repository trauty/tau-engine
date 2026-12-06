#include "tau/render/settings.h"

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/components/reflect.h"
#include "tau/log.h"
#include "tau/reflection.h"
#include "tau/reflection_json.h"

#include "json/json.hpp"
#include <algorithm>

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
        std::string g_preset;
        std::vector<std::string> g_overrides;
        bool g_clean = true;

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
            if (layer == nullptr || layer->type_hash != data::type_hash<graphics_settings_t>())
            {
                TAU_LOG_ERROR("SETTINGS", "Preset '{}' names no graphics settings asset", g_preset);
                return false;
            }
            return data::decode(layer->type_hash, &value, layer->fields, assets::path_of(g_layer)) && ok;
        }

        bool resolve()
        {
            graphics_settings_t resolved;
            bool ok = apply_preset(resolved);

            reflection::any_t value{std::in_place_type<graphics_settings_t>, resolved};
            for (const std::string& text : g_overrides)
            {
                nlohmann::json layer;
                if (!override_layer(text, layer))
                {
                    TAU_LOG_ERROR("SETTINGS", "--set {}: expected struct.field=value", text);
                    ok = false;
                    continue;
                }
                ok &= apply_layer(value, layer, "--set " + text);
            }

            g_settings = value.cast<graphics_settings_t>();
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
        g_clean = true;
        const bool ok = resolve();
        TAU_LOG_INFO("SETTINGS", "Preset '{}', {} override(s)", g_preset, g_overrides.size());
        return ok;
    }

    const graphics_settings_t& get() { return g_settings; }

    void set(const graphics_settings_t& value) { g_settings = value; }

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
        structure<renderer::aa_settings_t>(ctx, "Anti-Aliasing")
            .field<&renderer::aa_settings_t::mode>("Mode")
            .field<&renderer::aa_settings_t::taa_accumulate>("TAA Accumulate (measurement)");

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
            .field<&shadows_t::local_face_budget>("Local Face Budget")
            .field<&shadows_t::local_pack_spots>("Pack Spot Lights");

        using geometry_t = renderer::geometry_settings_t;
        structure<geometry_t>(ctx, "Geometry")
            .field<&geometry_t::lod_error_px>("LOD Error (px)")
            .field<&geometry_t::forced_lod>("Forced LOD")
            .field<&geometry_t::occlusion>("Occlusion")
            .field<&geometry_t::cone_culling>("Cone Culling")
            .field<&geometry_t::freeze>("Freeze Culling");

        using lighting_t = renderer::lighting_settings_t;
        structure<lighting_t>(ctx, "Lighting")
            .field<&lighting_t::ambient_scale>("Ambient Scale")
            .field<&lighting_t::dir_light>("Directional Light")
            .field<&lighting_t::local_lights>("Local Lights")
            .field<&lighting_t::brute_force_lights>("Brute Force Lights")
            .field<&lighting_t::decal_lights>("Decal Lights")
            .field<&lighting_t::transparency>("Transparency")
            .field<&lighting_t::transparency_reversed>("Transparency Reversed");

        using gi_t = renderer::gi_settings_t;
        enumeration<renderer::gi_level_e>(ctx, "GI Level");
        enumeration<renderer::gi_occlusion_e>(ctx, "GI Occlusion");
        structure<gi_t>(ctx, "GI")
            .field<&gi_t::level>("Level")
            .field<&gi_t::spacing_scale>("Probe Spacing Scale")
            .field<&gi_t::probe_rays>("Probe Rays")
            .field<&gi_t::cascades>("Cascades")
            .field<&gi_t::cascades_per_frame>("Cascades per Frame")
            .field<&gi_t::cache_budget>("Cache Budget")
            .field<&gi_t::cache_shadowed_lights>("Cache Shadowed Lights")
            .field<&gi_t::cache_bounce>("Cache Bounce")
            .field<&gi_t::gather_scale>("Gather Scale")
            .field<&gi_t::denoise_radius>("Denoise Radius")
            .field<&gi_t::occlusion>("Occlusion")
            .field<&gi_t::boost_frames>("Boost Frames")
            .field<&gi_t::freeze>("Freeze")
            .field<&gi_t::surface>("Surface GI")
            .field<&gi_t::overlay_probes>("Overlay Probes")
            .field<&gi_t::overlay_hits>("Overlay Hits")
            .field<&gi_t::overlay_misses>("Overlay Misses")
            .field<&gi_t::overlay_cascade>("Overlay Cascade");

        using reflections_t = renderer::reflection_settings_t;
        enumeration<renderer::reflection_trace_e>(ctx, "Reflection Trace");
        structure<reflections_t>(ctx, "Reflections")
            .field<&reflections_t::rough_max>("Max Roughness")
            .field<&reflections_t::fade>("Fade")
            .field<&reflections_t::trace>("Trace")
            .field<&reflections_t::scale>("Scale")
            .field<&reflections_t::ssr_thickness>("SSR Thickness")
            .field<&reflections_t::resolve>("Resolve")
            .field<&reflections_t::history>("History (s)")
            .field<&reflections_t::cache>("Read Cache")
            .field<&reflections_t::screen>("Read Screen");

        using probes_t = renderer::reflection_probe_settings_t;
        structure<probes_t>(ctx, "Reflection Probes")
            .field<&probes_t::enabled>("Enabled")
            .field<&probes_t::refit>("Refit")
            .field<&probes_t::box>("Box Projection")
            .field<&probes_t::specular_occlusion>("Specular Occlusion")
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
            .field<&volumetrics_t::dir_light>("Directional Light Scatter")
            .field<&volumetrics_t::local_lights>("Local Light Scatter")
            .field<&volumetrics_t::gi>("GI Scatter")
            .field<&volumetrics_t::gi_rays>("Fog on GI Rays")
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
            .field<&volumetrics_t::dense_light_grids>("Dense Light Grids")
            .field<&volumetrics_t::dense_animate>("Dense Animate");

        using path_trace_t = renderer::path_trace_settings_t;
        enumeration<renderer::path_trace_mode_e>(ctx, "Path Trace Mode");
        structure<path_trace_t>(ctx, "Path Tracer")
            .field<&path_trace_t::bounces>("Bounces")
            .field<&path_trace_t::max_samples>("Max Samples")
            .field<&path_trace_t::seed>("Seed")
            .field<&path_trace_t::mode>("Mode")
            .field<&path_trace_t::glass_shadows>("Glass Shadows");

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
            .field<&renderer::graphics_settings_t::volumetrics>("Volumetrics")
            .field<&renderer::graphics_settings_t::pt>("Path Tracer");

        structure<renderer::graphics_preset_ref_t>(ctx, "Graphics Preset")
            .field<&renderer::graphics_preset_ref_t::name>("Name")
            .field<&renderer::graphics_preset_ref_t::layer>("Layer");
        data_type<renderer::graphics_presets_t>(ctx, "Graphics Presets")
            .field<&renderer::graphics_presets_t::presets>("Presets")
            .field<&renderer::graphics_presets_t::default_preset>("Default Preset");
    }
} // namespace tau::reflection
