#pragma once

#include "tau/defines.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

// graphics settings in layers: struct defaults <- the preset's chain of partial assets <- the user layer (set(),
// load_user()) <- command line --set. The debug switches (render_debug_t): struct defaults <- the user's (set_debug(),
// load_debug()) <- --set debug.<path>. Passes read both through their view's view_settings_t (the main view's: the
// world data), a module built from a value compares at the frame boundary. Each resolve clamps every field to its range
// (the reflected metadata, then sanitize's rules across fields, logged): readers use the values as given. What a
// setting does: its tooltip in settings.cpp
namespace tau::renderer
{
    struct renderer_settings_t
    { bool vsync = true; };

    enum class dir_light_filter_e : u8
    {
        PCF,
        PCSS,
    };

    struct shadow_settings_t
    {
        bool dir_light_maps = true;
        u32 dir_light_resolution = 2048;
        f32 distance_scale = 1.0f;
        f32 first_cascade = 5.0f;
        f32 lod_error_texels = 1.0f;
        dir_light_filter_e dir_light_filter = dir_light_filter_e::PCSS;
        // view regions (regions.h) read cascades of their own, fitted to their pixels through their cameras (an atlas
        // per region on screen); off: the view's, a ray outside them
        bool region_cascades = true;
        f32 pcss_history = 0.1f;
        bool local_maps = true;
        u32 local_resolution = 4096;
        u32 local_tile = 256;
        u32 local_face_budget = 48;
        f32 sway_distance = 20.0f;
        u32 untested_rays = 4;
    };

    struct lighting_settings_t
    {
        f32 ambient_scale = 0.3f;
        // how much of flicker_t's dimming shows, 0: every lamp at its average
        f32 flicker = 1.0f;

        bool operator==(const lighting_settings_t&) const = default;
    };

    // gi_occlusion.h
    enum class gi_occlusion_e : u8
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
        u32 probe_rays = 32;
        u32 cascades = 6;
        u32 cascades_per_frame = 1;
        u32 cache_budget = 60000;
        u32 bounce_rays = 2;
        u32 cache_shadowed_lights = 2;
        u32 gather_scale = 2;
        u32 denoise_radius = 16;
        f32 denoise_settled = 0.5f;
        gi_occlusion_e occlusion = gi_occlusion_e::HIGH;
        u32 boost_frames = 32;
        // view links' far sides past the cascades with a probe volume of their own, at most (gi.h)
        u32 far_sides = 3;
    };

    enum class reflection_trace_e : u8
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
        f32 metal_rough_max = 0.33f;
        f32 fade = 0.2f;
        reflection_trace_e trace = reflection_trace_e::AUTO;
        u32 scale = 2;
        f32 ssr_thickness = 0.03f;
        bool resolve = true;
        f32 history = 0.3f;
    };

    // reflection_probes.h
    struct reflection_probe_settings_t
    {
        bool enabled = true;
        u32 faces_per_frame = 1;
        f32 refresh_blend = 0.25f;
        f32 rough_max = 0.7f;
        f32 refit_max = 4.0f;
    };

    // fog_lights.slang
    enum class volumetric_pixel_e : u8
    {
        OFF,
        OPTED_IN,
        ALL,
    };

    // volumetrics.h, the dense march fog_dense.slang
    struct volumetric_settings_t
    {
        bool enabled = true;
        u32 columns = 160;
        u32 slices = 64;
        f32 distance_scale = 1.0f;
        f32 history = 0.15f;
        bool beyond = true;
        bool light_transmittance = true;
        bool smooth = true;
        volumetric_pixel_e per_pixel = volumetric_pixel_e::OPTED_IN;
        u32 per_pixel_samples = 8;
        u32 per_pixel_scale = 2;
        bool dense_per_pixel = true;
        u32 dense_scale = 2;
        u32 dense_steps = 64;
        u32 dense_light_grids = 4;
        // the simulated fog volumes (render/fog_sim.h)
        f32 sim_rate = 30.0f;
        u32 sim_iterations = 4;
        f32 sim_cell_scale = 1.0f;
        f32 sim_voxel_scale = 1.0f;
        f32 sim_distance = 40.0f;
    };

    // path_trace.h
    enum class path_trace_mode_e : u8
    {
        FULL,
        DIFFUSE,
        INDIRECT,
        IRRADIANCE,
        DIRECT,
    };

    struct path_trace_settings_t
    {
        u32 bounces = 16;
        u32 max_samples = 4096;
        u32 seed = 0;
        path_trace_mode_e mode = path_trace_mode_e::FULL;
        bool glass_shadows = true;
        // a frame traces 1 / split of the pixels; 0: as many as frame_ms fits (the trace's own GPU time)
        u32 split = 0;
        f32 frame_ms = 100.0f;
    };

    struct geometry_settings_t
    { f32 lod_error_px = 1.0f; };

    // render/particles.h
    struct particle_settings_t
    {
        // large ROUND sprites (smoke) in layers of half the resolution
        bool half_resolution = true;
    };

    // the main view's regions (render/regions.h): what view_link_t surfaces show
    struct view_link_settings_t
    {
        // links seen through links: 1 none; a surface past it shows its own material
        i32 max_depth = 2;
        // regions per frame at most (each a cull, a prepass and a resolve), the nearest kept
        i32 max_regions = 8;
        // a region whose camera lies past the view's finest light grid cascade bins the lights, decals and reflection
        // probes around its own camera (regions.h region_t::grids)
        bool region_grids = true;
    };

    // render/post/aa.h; the jittering modes offset the main view's projection (aa::jitter, GlobalData.jitter)
    enum class aa_mode_e : u8
    {
        OFF,
        SMAA,
        SMAA_T2X,
        TAA,
        // AMD FSR 3.1's temporal resolve (render/post/fsr3.h)
        FSR3,
    };

    struct aa_settings_t
    {
        aa_mode_e mode = aa_mode_e::SMAA_T2X;
        // the render resolution per axis as a share of the output's, for the modes that upscale (aa::upscales: FSR3);
        // the others render at the output's
        f32 render_scale = 1.0f;
        // the resolve's sharpening where it has one (FSR3: RCAS, linear: 1 its strongest), 0 none
        f32 sharpness = 0.0f;
    };

    // the image effects a player may turn off; how strong they are is the view profile's
    struct post_settings_t
    { bool bloom = true; };

    // a target, not enforced: the profiler shows the GPU memory in use against it
    struct memory_settings_t
    {
        // MB, 0: none
        u32 budget_mb = 2048;
    };

    // the --set path is <member>.<field>, e.g. shadows.first_cascade
    struct graphics_settings_t
    {
        renderer_settings_t renderer;
        aa_settings_t aa;
        shadow_settings_t shadows;
        geometry_settings_t geometry;
        view_link_settings_t view_links;
        lighting_settings_t lighting;
        gi_settings_t gi;
        reflection_settings_t reflections;
        reflection_probe_settings_t probes;
        volumetric_settings_t volumetrics;
        particle_settings_t particles;
        post_settings_t post;
        memory_settings_t memory;
    };

    struct lighting_debug_t
    {
        bool dir_light = true;
        bool local_lights = true;
        bool light_grid_culling = true;
        bool decal_lights = true;
        bool transparency = true;
        bool particles = true;

        bool operator==(const lighting_debug_t&) const = default;
    };

    struct gi_debug_t
    {
        bool cache_bounce = true;
        bool screen_cells = true;
        bool freeze = false;
        bool surface = true;
        bool overlay_probes = false;
        bool overlay_hits = false;
        bool overlay_misses = false;
        i32 overlay_cascade = -1;
    };

    struct reflection_debug_t
    {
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
    enum class view_level_e : u8
    {
        // everything the settings ask for
        FULL,
        // direct light and the sky: no GI, reflections, probes or fog, one ray towards the directional light instead of
        // cascades, SMAA 1x for any anti-aliasing mode, no screen-sized histories (its scene colour and depth
        // transient). Another world's views run at it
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
    // the engine's preset table: named chains of partial graphics_settings_t assets, in menu order
    constexpr std::string_view ENGINE_PRESETS_PATH = "engine://assets/settings/graphics_presets.data";

    struct args_t
    {
        // empty: the table's default
        std::string preset;
        // "shadows.first_cascade=2.5"
        std::vector<std::string> overrides;
    };

    // a leaf the command line's --set holds at its value
    struct pin_t
    {
        // reflection::path_hash from the settings struct (render_debug_t's: without debug.)
        u32 path = 0;
        // as given: "shadows.first_cascade=2.5"
        std::string text;
    };

    // --preset=NAME, --set PATH=VALUE, --set=PATH=VALUE; i moves past what it took
    TAU_ENGINE_API bool take_arg(i32 argc, char** argv, i32& i, args_t& out);

    // false: no preset table, an unknown preset or a rejected override, each logged; the rest still applies
    bool init(const args_t& args);
    // a project's table (its chains may name the engine's layers), empty: the engine's. Resolves again; the preset
    // asked for stays asked for when this table lacks it (the default meanwhile)
    TAU_ENGINE_API bool use_presets(std::string_view table_path);
    // resolves again when the table or a layer of the preset changed (an edit, a reload); once per frame
    void refresh();
    // changes whenever the resolved settings do
    TAU_ENGINE_API u32 version();

    TAU_ENGINE_API const graphics_settings_t& get();
    // the user layer becomes value's difference from defaults <- preset (a preference it has stays, equal or not); a
    // field --set pins keeps the layer's value
    TAU_ENGINE_API void set(const graphics_settings_t& value);
    // leaf paths the user layer sets, sorted (reflection::path_hash)
    TAU_ENGINE_API std::span<const u32> overrides();
    TAU_ENGINE_API void reset_override(u32 path);
    TAU_ENGINE_API void reset_overrides();
    // the graphics leaves --set pins, sorted by path
    TAU_ENGINE_API std::span<const pin_t> pinned();

    // the preset picked and the user layer as JSON text, {"preset": ..., "values": {...}}: the game picks the file
    TAU_ENGINE_API std::string save_user();
    // as save_user wrote it; replaces both (a --preset on the command line still wins); false: not JSON, an unknown
    // preset or a rejected value, each logged, the rest still applies
    TAU_ENGINE_API bool load_user(std::string_view text);

    TAU_ENGINE_API const render_debug_t& debug();
    // the user's switches become value; a field --set pins keeps the user's
    TAU_ENGINE_API void set_debug(const render_debug_t& value);
    // the debug leaves --set debug.<path> pins, sorted by path
    TAU_ENGINE_API std::span<const pin_t> debug_pinned();
    // the user's switches as JSON text, their difference from the defaults
    TAU_ENGINE_API std::string save_debug();
    // as save_debug wrote it, over the defaults; false: not JSON or a rejected value, each logged, the rest still
    // applies
    TAU_ENGINE_API bool load_debug(std::string_view text);
    // the settings and switches at a view's level
    TAU_ENGINE_API view_settings_t for_view(view_level_e level);

    // names in the table's order
    TAU_ENGINE_API std::span<const std::string> presets();
    TAU_ENGINE_API std::string_view preset();
    // drops the user layer's fields any preset of the table sets but preferences (reflection::preference: the AA mode;
    // the rest stay, e.g. VSync) and a --preset
    TAU_ENGINE_API bool select_preset(std::string_view name);

    // init, use_presets and every later select took every value
    TAU_ENGINE_API bool clean();
} // namespace tau::renderer::settings
