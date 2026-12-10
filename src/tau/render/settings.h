#pragma once

#include "tau/defines.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

// graphics settings: struct defaults <- preset (a partial data asset) <- command line --set; the debug switches
// (render_debug_t) are their own layer: struct defaults <- --set debug.<path>, then the editor's edits. Passes read
// both through their view's view_settings_t (the main view's: the world data); a module that built something from a
// value compares at the frame boundary. resolve and set clamp every field to its range (settings.cpp sanitize,
// logged): readers use the values as given
namespace tau::renderer
{
    struct renderer_settings_t
    { bool vsync = true; };

    // the directional light cascades' filter
    enum class dir_light_filter_e : u8_t
    {
        // 5x5 texels in 9 taps, inline in the lighting
        PCF,
        // penumbrae from the directional light's size and the blocker distance, in a filter pass with its own history
        PCSS,
    };

    struct shadow_settings_t
    {
        // the directional light's cascades; off: one ray towards the directional light
        bool dir_light_maps = true;
        // a cascade's side in texels (the atlas is twice that), 64..8192 in steps of 64
        u32_t dir_light_resolution = 2048;
        // multiplies the scene's base shadow distance
        f32 distance_scale = 1.0f;
        // 0 uniform, 1 logarithmic cascade splits
        f32 split_lambda = 0.8f;
        // the coarsest level whose error stays below this many cascade texels; 0: level 0
        f32 lod_error_texels = 1.0f;
        // screen-space march towards the directional light after the cascades, metres; 0: off
        f32 contact_length = 0.0f;
        dir_light_filter_e dir_light_filter = dir_light_filter_e::PCF;
        // PCSS: seconds of history per pixel; 0: this frame's taps only
        f32 pcss_history = 0.1f;
        // PCSS: an edge-aware blur as wide as the penumbrae around
        bool pcss_spatial = false;
        // the local lights' atlas (cube faces, a spot's one face); off: one ray per light and pixel
        bool local_maps = true;
        // the atlas side in texels, 1024..8192, a multiple of local_tile
        u32_t local_resolution = 4096;
        // a face's side in texels: 256, 128 or 64; a light takes 6 faces (or a sixth of them, a spot)
        u32_t local_tile = 256;
        // faces rendered per frame at most (0..256): the rest wait (a moving light's shadow lags)
        u32_t local_face_budget = 48;
    };

    struct lighting_settings_t
    {
        // the ambient with the GI off (diffuse and specular): the sky x this
        f32 ambient_scale = 0.3f;

        bool operator==(const lighting_settings_t&) const = default;
    };

    // the screen GI's directional occlusion (gi_occlusion.h): off, 1/4 res with a slice per frame, 1/2 res with two
    enum class gi_occlusion_e : u8_t
    {
        OFF,
        HIGH,
        VERY_HIGH,
    };

    // the GI's world side (gi.h)
    struct gi_settings_t
    {
        // off: no world data (readers fall back to the sky's ambient), no screen side
        bool enabled = true;
        // multiplies the scene's probe spacing
        f32 spacing_scale = 1.0f;
        // per probe and update, 1..64
        u32_t probe_rays = 32;
        // the finest cascades updated, 1..6 (the others keep no data)
        u32_t cascades = 6;
        // cascade updates per frame, 1..2: cascade 0 every other update, the others in turn
        u32_t cascades_per_frame = 1;
        // radiance cache entries shaded per frame at most, 1..65536
        u32_t cache_budget = 40000;
        // lights per cache shade with a shadow test (the brightest), the rest scaled by their visibility
        u32_t cache_shadowed_lights = 2;
        // the screen side (gi_screen.h): a gather ray per scale^2 pixel block (2: half res, 4: quarter), 1, 2 or 4
        u32_t gather_scale = 2;
        // the gather's denoise radius in gather texels, 1..24
        u32_t denoise_radius = 16;
        // the occlusion of the diffuse GI and the specular's; off: the gather's near-field obscurance occludes the
        // specular only
        gi_occlusion_e occlusion = gi_occlusion_e::HIGH;
        // after a start or load, a cut of the main view, a full lighting change (and in a changed region for as long):
        // probes and cache entries follow at once, easing back to their hysteresis over this many frames (a smaller
        // lighting change: from lower down, fewer); 0: never
        u32_t boost_frames = 32;
    };

    // how the reflections find their hits (reflections.h)
    enum class reflection_trace_e : u8_t
    {
        // ray traced
        RAYS,
        // screen-space: marched through the depth, last frame's lit image at a hit, the specular ambient where the
        // screen doesn't know (behind a thick object, off screen)
        SSR,
        // marched, then ray traced where the march found nothing
        HYBRID,
        // rays where the device traces in hardware (every device of the minimum spec), else SSR
        AUTO,
    };

    // reflections (reflections.h): a GGX ray per scale^2 pixel block below rough_max, resolved at full resolution and
    // blended over seconds; independent of the GI (without it the hits take the sky's ambient)
    struct reflection_settings_t
    {
        // traced below this roughness, fading in over the top `fade` of the range; 0: off (the specular ambient alone)
        f32 rough_max = 0.3f;
        f32 fade = 0.2f;
        reflection_trace_e trace = reflection_trace_e::AUTO;
        // a ray per scale^2 pixel block, 1, 2 or 4
        u32_t scale = 2;
        // SSR's surface thickness: x the depth at the hit, + 5 cm
        f32 ssr_thickness = 0.03f;
        // each pixel weighs the rays around it by its lobe; off: its block's ray alone
        bool resolve = true;
        // seconds of history (64 frames at most); 0: this frame's rays alone
        f32 history = 0.3f;
    };

    // reflection probes (reflection_probes.h): captured at runtime from their capture points, one probe at a time in
    // turn; independent of the GI (without it the hits take the sky's ambient and nothing refits them)
    struct reflection_probe_settings_t
    {
        // probes replace the specular ambient where they cover; off: none, no capture work (their cubes freed)
        bool enabled = true;
        // cube faces captured per frame (1..6); the load fade-in (gi.boost_frames) raises it so every probe is
        // captured inside it
        u32_t faces_per_frame = 1;
        // a refresh's blend into the last capture (replacing inside the fade-in, easing back); 0: no refresh, only
        // new and changed probes captured
        f32 refresh_blend = 0.25f;
        // the probe term fades out over the 0.2 below this roughness (the specular ambient above)
        f32 rough_max = 0.7f;
        // the refit's ratio at most
        f32 refit_max = 4.0f;
    };

    // which local lights scatter per pixel (fog_lights.slang) instead of in the froxels
    enum class volumetric_pixel_e : u8_t
    {
        // none: every light in the froxels
        OFF,
        // the lights whose volumetric mode says so
        OPTED_IN,
        // every light (debugging, the froxels against the per-pixel path)
        ALL,
    };

    // volumetric fog (volumetrics.h): froxels around the main view wherever the scene has fog (the environment's height
    // fog or a fog volume), lit by the directional light, the local lights and the GI, blended over seconds; off: no
    // fog drawn, its grid freed (the directional light still dims through the medium on surfaces)
    struct volumetric_settings_t
    {
        bool enabled = true;
        // the grid's columns at 16:9 (160: 160 x 90), 16..512; any other aspect keeps that cell count per slice,
        // split by the aspect (square 120 x 120, portrait 90 x 160), at most a cell per 4 px
        u32_t columns = 160;
        // depth slices, exponential from 0.5 m to the scene's fog distance, 8..256
        u32_t slices = 128;
        // multiplies the scene's fog distance
        f32 distance_scale = 1.0f;
        // seconds of history (the per-frame jitter converges in it, 50 frames at most); 0: this frame's alone
        f32 history = 0.15f;
        // the height fog past the grid's far end, analytically (unshadowed directional light, the sky's ambient)
        bool beyond = true;
        // the local lights dim through the medium between them and what they light (surfaces, glass, the GI's and
        // reflections' hits, the froxels), as the directional light does; off: they reach it undimmed
        bool light_transmittance = true;
        // the grid read with a cubic B-spline across the screen (no cell edges near lights); off: one linear tap
        bool smooth = true;
        // a light beside a froxel taken at this many points along the cell's depth (a single jittered sample misses
        // the peak by the light: its halo flickers and averages ~30 % dark), 1..32; 1: the jittered point alone
        u32_t near_taps = 8;
        // the local lights scattering per pixel: the in-scatter along each pixel's ray through their cones and spheres,
        // shadowed, blended over `history` seconds
        volumetric_pixel_e per_pixel = volumetric_pixel_e::OPTED_IN;
        // samples per light along each ray, every frame, at most, 1..64 (a ray passing through it: by the angle its
        // segment spans seen from the light)
        u32_t per_pixel_samples = 8;
        // pixels per evaluated texel along each axis (2: half res, read through a depth-aware upsample), 1..4
        u32_t per_pixel_scale = 2;
        // the dense fog volumes ray-marched per pixel (fog_dense.slang); off: the froxels take them
        bool dense_per_pixel = true;
        // the march's pixels per texel along each axis (2: half res, read through a depth-aware upsample), 1..4
        u32_t dense_scale = 2;
        // steps along a pixel's ray through the dense volumes at most, 4..512 (fewer where the voxels are coarser)
        u32_t dense_steps = 64;
        // per dense volume, the local lights reaching it with a transmittance grid of their own (the others: a short
        // chord through its density), 0..TAU_FOG_DENSE_LIGHT_GRIDS
        u32_t dense_light_grids = 4;
    };

    // the path tracer's estimator (path_trace.h)
    enum class path_trace_mode_e : u8_t
    {
        // Lambert + GGX, normal maps
        FULL,
        // Lambert only, metals black
        DIFFUSE,
        // DIFFUSE without emission or light at the first event: the light that scattered at least once
        INDIRECT,
        // INDIRECT on a white first hit, sky pixels black: E / pi there
        IRRADIANCE,
        // FULL's first event only (a surface's emission, directional light and lights, or a fog collision's; the sky
        // behind it): the raster's direct terms at ambient 0, its fog without the GI scatter
        DIRECT,
    };

    // the ground-truth path tracer (debug view "Path traced")
    struct path_trace_settings_t
    {
        // after the camera ray; Russian roulette from the second
        u32_t bounces = 4;
        // samples per pixel, then it stops
        u32_t max_samples = 4096;
        // another seed: an independent image (noise estimates)
        u32_t seed = 0;
        path_trace_mode_e mode = path_trace_mode_e::FULL;
        // shadow rays through glass take its transmission (exact for thin glass); off: they pass it, as the raster's
        // shadows do
        bool glass_shadows = true;
    };

    struct geometry_settings_t
    {
        // projected simplification error a level may have, in pixels; 0: level 0
        f32 lod_error_px = 1.0f;
    };

    // the anti-aliasing (render/post/aa.h): SMAA on the display image, TAA on the HDR; the jittering modes offset the
    // main view's projection by a sub-pixel amount per frame (aa::jitter, GlobalData.jitter)
    enum class aa_mode_e : u8_t
    {
        OFF,
        // SMAA 1x: geometric edges, no history
        SMAA,
        // SMAA on two jittered frames, last frame's reprojected by the motion: sub-pixel detail as well
        SMAA_T2X,
        // temporal: a new sub-pixel position every frame, accumulated in a history reprojected by the motion and
        // clipped to the pixel's neighbourhood (render/post/taa.h)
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
        // off drops the directional light (the sky stays)
        bool dir_light = true;
        // off leaves only the directional light, sky and emission
        bool local_lights = true;
        // off: the light grid lists every light in every cell, up to its cap (checks its culling)
        bool light_grid_culling = true;
        // off leaves emissive decals' emission without its area light
        bool decal_lights = true;
        // off skips the transparent domain
        bool transparency = true;

        bool operator==(const lighting_debug_t&) const = default;
    };

    struct gi_debug_t
    {
        // the cache shading adds the probes' irradiance (multi-bounce); off: direct light only
        bool cache_bounce = true;
        // the cascades, their schedule and the cache stay as they are
        bool freeze = false;
        // off: surfaces take no GI and no ambient (the world side keeps running for the fog's light)
        bool surface = true;
        // an overlay on the main view: the probes (dimmed until traced, grey when buried), and of every 16th probe of
        // the set traced last the ray hits (green front face, red back face) and misses
        bool overlay_probes = false;
        bool overlay_hits = false;
        bool overlay_misses = false;
        // the probes' cascade shown, -1: all
        i32 overlay_cascade = -1;
    };

    struct reflection_debug_t
    {
        // off: hits never read the radiance cache / last frame's image (shaded instead)
        bool cache = true;
        bool screen = true;
    };

    struct reflection_probe_debug_t
    {
        // off: no refit by the pixel's ambient over the probe's irradiance / no box projection / no specular occlusion
        // on the probe term
        bool refit = true;
        bool box = true;
        bool specular_occlusion = true;
    };

    struct volumetric_debug_t
    {
        // off: the directional light / the local lights / the GI scatter nothing (the fog still absorbs)
        bool dir_light = true;
        bool local_lights = true;
        bool gi = true;
        // off: the GI's rays pass the fog untouched
        bool gi_rays = true;
        // the dense volumes' wind and evolution run; off: their noise stays where it is (a still image the path
        // tracer can converge on)
        bool dense_animate = true;
    };

    struct geometry_debug_t
    {
        // >= 0: this level everywhere
        i32 forced_lod = -1;
        bool occlusion = true;
        bool cone_culling = true;
        // the cull camera, Hi-Z and levels stay as they are
        bool freeze = false;
    };

    // switches for looking into the renderer, not a preset's or a player's; the --set path is debug.<member>.<field>,
    // e.g. debug.lighting.local_lights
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
