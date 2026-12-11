#pragma once

#include "tau/defines.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

// graphics settings: struct defaults <- preset (a partial data asset) <- command line --set; the debug switches
// (render_debug_t): struct defaults <- --set debug.<path>, then the editor's edits. Passes read both through their
// view's view_settings_t (the main view's: the world data), a module built from a value compares at the frame boundary.
// resolve / set clamp each field to its range (the reflected metadata, then sanitize's rules across fields, logged):
// readers use the values as given. What a setting does: its tooltip in settings.cpp
namespace tau::renderer
{
    struct renderer_settings_t
    { bool vsync = true; };

    enum class dir_light_filter_e : u8_t
    {
        PCF,
        PCSS,
    };

    struct shadow_settings_t
    {
        bool dir_light_maps = true;
        u32_t dir_light_resolution = 2048;
        f32 distance_scale = 1.0f;
        f32 split_lambda = 0.8f;
        f32 lod_error_texels = 1.0f;
        f32 contact_length = 0.0f;
        dir_light_filter_e dir_light_filter = dir_light_filter_e::PCF;
        f32 pcss_history = 0.1f;
        bool pcss_spatial = false;
        bool local_maps = true;
        u32_t local_resolution = 4096;
        u32_t local_tile = 256;
        u32_t local_face_budget = 48;
    };

    struct lighting_settings_t
    {
        f32 ambient_scale = 0.3f;

        bool operator==(const lighting_settings_t&) const = default;
    };

    // gi_occlusion.h
    enum class gi_occlusion_e : u8_t
    {
        OFF,
        HIGH,
        VERY_HIGH,
    };

    // gi.h, the screen side gi_screen.h
    struct gi_settings_t
    {
        bool enabled = true;
        f32 spacing_scale = 1.0f;
        u32_t probe_rays = 32;
        u32_t cascades = 6;
        u32_t cascades_per_frame = 1;
        u32_t cache_budget = 40000;
        u32_t cache_shadowed_lights = 2;
        u32_t gather_scale = 2;
        u32_t denoise_radius = 16;
        gi_occlusion_e occlusion = gi_occlusion_e::HIGH;
        u32_t boost_frames = 32;
    };

    enum class reflection_trace_e : u8_t
    {
        RAYS,
        SSR,
        HYBRID,
        AUTO,
    };

    // reflections.h
    struct reflection_settings_t
    {
        f32 rough_max = 0.3f;
        f32 fade = 0.2f;
        reflection_trace_e trace = reflection_trace_e::AUTO;
        u32_t scale = 2;
        f32 ssr_thickness = 0.03f;
        bool resolve = true;
        f32 history = 0.3f;
    };

    // reflection_probes.h
    struct reflection_probe_settings_t
    {
        bool enabled = true;
        u32_t faces_per_frame = 1;
        f32 refresh_blend = 0.25f;
        f32 rough_max = 0.7f;
        f32 refit_max = 4.0f;
    };

    // fog_lights.slang
    enum class volumetric_pixel_e : u8_t
    {
        OFF,
        OPTED_IN,
        ALL,
    };

    // volumetrics.h, the dense march fog_dense.slang
    struct volumetric_settings_t
    {
        bool enabled = true;
        u32_t columns = 160;
        u32_t slices = 128;
        f32 distance_scale = 1.0f;
        f32 history = 0.15f;
        bool beyond = true;
        bool light_transmittance = true;
        bool smooth = true;
        u32_t near_taps = 8;
        volumetric_pixel_e per_pixel = volumetric_pixel_e::OPTED_IN;
        u32_t per_pixel_samples = 8;
        u32_t per_pixel_scale = 2;
        bool dense_per_pixel = true;
        u32_t dense_scale = 2;
        u32_t dense_steps = 64;
        u32_t dense_light_grids = 4;
    };

    // path_trace.h
    enum class path_trace_mode_e : u8_t
    {
        FULL,
        DIFFUSE,
        INDIRECT,
        IRRADIANCE,
        DIRECT,
    };

    struct path_trace_settings_t
    {
        u32_t bounces = 4;
        u32_t max_samples = 4096;
        u32_t seed = 0;
        path_trace_mode_e mode = path_trace_mode_e::FULL;
        bool glass_shadows = true;
    };

    struct geometry_settings_t
    { f32 lod_error_px = 1.0f; };

    // render/post/aa.h; the jittering modes offset the main view's projection (aa::jitter, GlobalData.jitter)
    enum class aa_mode_e : u8_t
    {
        OFF,
        SMAA,
        SMAA_T2X,
        TAA,
    };

    struct aa_settings_t
    { aa_mode_e mode = aa_mode_e::SMAA_T2X; };

    // the --set path is <member>.<field>, e.g. shadows.split_lambda
    struct graphics_settings_t
    {
        renderer_settings_t renderer;
        aa_settings_t aa;
        shadow_settings_t shadows;
        geometry_settings_t geometry;
        lighting_settings_t lighting;
        gi_settings_t gi;
        reflection_settings_t reflections;
        reflection_probe_settings_t probes;
        volumetric_settings_t volumetrics;
    };

    struct lighting_debug_t
    {
        bool dir_light = true;
        bool local_lights = true;
        bool light_grid_culling = true;
        bool decal_lights = true;
        bool transparency = true;

        bool operator==(const lighting_debug_t&) const = default;
    };

    struct gi_debug_t
    {
        bool cache_bounce = true;
        bool freeze = false;
        bool surface = true;
        bool overlay_probes = false;
        bool overlay_hits = false;
        bool overlay_misses = false;
        i32 overlay_cascade = -1;
    };

    struct reflection_debug_t
    {
        bool cache = true;
        bool screen = true;
    };

    struct reflection_probe_debug_t
    {
        bool refit = true;
        bool box = true;
        bool specular_occlusion = true;
    };

    struct volumetric_debug_t
    {
        bool dir_light = true;
        bool local_lights = true;
        bool gi = true;
        bool gi_rays = true;
        bool dense_animate = true;
    };

    struct geometry_debug_t
    {
        i32 forced_lod = -1;
        bool occlusion = true;
        bool cone_culling = true;
        bool freeze = false;
    };

    // the --set path is debug.<member>.<field>, e.g. debug.lighting.local_lights
    struct render_debug_t
    {
        lighting_debug_t lighting;
        gi_debug_t gi;
        reflection_debug_t reflections;
        reflection_probe_debug_t probes;
        volumetric_debug_t volumetrics;
        geometry_debug_t geometry;
        path_trace_settings_t pt;
    };

    // how much of the renderer a view runs
    enum class view_level_e : u8_t
    {
        // everything the settings ask for
        FULL,
        // direct light and the sky: no anti-aliasing, GI, reflections, probes or fog, one ray towards the directional
        // light instead of cascades, no screen-sized histories (its scene colour and depth transient)
        PREVIEW,
    };

    // what a view renders with this frame: the graphics settings at its level, the debug switches
    struct view_settings_t
    {
        view_level_e level = view_level_e::FULL;
        graphics_settings_t graphics;
        render_debug_t debug;
    };
} // namespace tau::renderer

namespace tau::renderer::settings
{
    // the preset table: named partial graphics_settings_t assets, in menu order
    constexpr std::string_view PRESETS_PATH = "engine://assets/settings/graphics_presets.data";

    struct args_t
    {
        // empty: the table's default
        std::string preset;
        // "shadows.split_lambda=0.5"
        std::vector<std::string> overrides;
    };

    // --preset=NAME, --set PATH=VALUE, --set=PATH=VALUE; i moves past what it took
    TAU_ENGINE_API bool take_arg(i32 argc, char** argv, i32& i, args_t& out);

    // false: no preset table, an unknown preset or a rejected override, each logged; the rest still applies
    bool init(const args_t& args);
    // resolves again when the table or the selected preset changed (an edit, a reload); once per frame
    void refresh();

    TAU_ENGINE_API const graphics_settings_t& get();
    TAU_ENGINE_API void set(const graphics_settings_t& value);
    TAU_ENGINE_API const render_debug_t& debug();
    TAU_ENGINE_API void set(const render_debug_t& value);
    // the settings and switches at a view's level
    TAU_ENGINE_API view_settings_t for_view(view_level_e level);

    // names in the table's order
    TAU_ENGINE_API std::span<const std::string> presets();
    TAU_ENGINE_API std::string_view preset();
    // resolves defaults <- preset <- the command line again (the debug switches stay as they are)
    TAU_ENGINE_API bool select_preset(std::string_view name);

    // init and every later select took every value
    TAU_ENGINE_API bool clean();
} // namespace tau::renderer::settings
