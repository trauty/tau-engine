#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/hash.h"
#include "tau/math.h"
#include "tau/render/decals.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/shader_shared.h"

#include <array>
#include <iterator>
#include <optional>
#include <span>
#include <string_view>

namespace tau
{
    struct texture_t;
    struct mesh_t;
    struct material_t;
    struct world_t;
} // namespace tau

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer
{
    // views drawn per frame (their globals slots); views past it are dropped with an error
    constexpr u32 MAX_VIEWS_PER_FRAME = 32;

    // producer orders; below LIGHTING: after the G-buffer, before the lighting reads it (the outputs are declared,
    // nothing post wrote them)
    constexpr i32 FEATURE_ORDER_LIGHTING = 0;
    constexpr i32 FEATURE_ORDER_AFTER_POST = 1000;
    constexpr i32 FEATURE_ORDER_OVERLAY = FEATURE_ORDER_AFTER_POST + 10;
    constexpr i32 FEATURE_ORDER_UI = FEATURE_ORDER_AFTER_POST + 100;
} // namespace tau::renderer

// the frame: views, the frame loop, the per view globals, then the graph part (post and every pass producer)
namespace tau::renderer::frame
{
#define TAU_DEBUG_VIEW_ENUMERATOR(name, value, label, key, kind, output) name = value,

    // the same list drives the shader's constants and the editor's dropdown
    enum class debug_view_e : u32
    {
        TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_ENUMERATOR)
    };

#undef TAU_DEBUG_VIEW_ENUMERATOR

    // views without a debug view set: the lit image
    constexpr debug_view_e DEFAULT_DEBUG_VIEW = debug_view_e::OFF;

    // what the frame draws for a debug view (shader_shared.h's list)
    enum class debug_view_kind_e : u8
    {
        SHADED,
        LIT,
        UNLIT,
    };

    enum class debug_view_output_e : u8
    {
        HDR,
        RAW,
    };

    struct debug_view_info_t
    {
        debug_view_kind_e kind;
        debug_view_output_e output;
        // the command line's and saved files' name (the runner's --view)
        std::string_view key;
    };

#define TAU_DEBUG_VIEW_INFO(name, value, label, key, kind, output)                                                     \
    debug_view_info_t{debug_view_kind_e::kind, debug_view_output_e::output, key},

    inline constexpr debug_view_info_t DEBUG_VIEW_INFO[] = {TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_INFO)};

#undef TAU_DEBUG_VIEW_INFO

    constexpr debug_view_info_t debug_view_info(debug_view_e v) { return DEBUG_VIEW_INFO[static_cast<u32>(v)]; }

    // by its key, nullopt: no such view
    constexpr std::optional<debug_view_e> find_debug_view(std::string_view key)
    {
        for (u32 i = 0; i < std::size(DEBUG_VIEW_INFO); i++)
        {
            if (DEBUG_VIEW_INFO[i].key == key) { return static_cast<debug_view_e>(i); }
        }
        return std::nullopt;
    }

    // display colours: no exposure, tone mapping, anti-aliasing or effects
    constexpr bool debug_view_raw(debug_view_e v) { return debug_view_info(v).output == debug_view_output_e::RAW; }

    // the view that drives the camera-centred world data (the GI, the light grid, the probes, the local shadows'
    // faces, the world exposure); the engine fills it from the scene's active camera unless it is submitted. A frame
    // without it: the first view of the frame's world
    constexpr u32 MAIN_VIEW = "MainView"_h;

    // a view to render: the camera's pose and lens; the renderer builds the matrices (camera_system::matrices) and
    // adds the anti-aliasing's sub-pixel jitter. Its size is its output's (submit_output_target), rendered smaller
    // where the anti-aliasing upscales (aa.render_scale)
    struct view_desc_t
    {
        vec3 position;
        vec3 forward = {0.0f, 0.0f, -1.0f};
        vec3 up = {0.0f, 1.0f, 0.0f};
        // vertical, degrees
        f32 fov_deg = 45.0f;
        f32 z_near = 0.1f;
        // the world it shows, null: the frame's (render's). Another world's view runs at the PREVIEW level (the GI,
        // probes, local shadow maps and fog are the frame's world's data); MAIN_VIEW always shows the frame's world
        world_t* world = nullptr;
        // its group in the GPU timers (a profiler's row), read while the frame records; null: "Main view" for
        // MAIN_VIEW, else the hash
        const char* label = nullptr;
    };

    // a view as this frame renders it
    struct render_view_t
    {
        u32 name_hash = 0;
        // view_desc_t's
        const char* label = nullptr;
        mat4 view;
        // with the jitter, as the GPU draws (GlobalData)
        mat4 projection;
        mat4 view_proj;
        // without it: what overlays drawn after the anti-aliasing project with (find_overlay_globals_offset)
        mat4 unjittered_projection;
        vec3 position;
        // the render resolution: every pass before the anti-aliasing's resolve (the G-buffer, lighting, GI, fog,
        // reflections, transparency; GlobalData.render_size)
        VkExtent2D extent{};
        // the output's: the resolve on (post, overlays, the UI); extent unless the anti-aliasing upscales
        VkExtent2D output_extent{};
        f32 z_near = 0.0f;
        // the anti-aliasing the view gets: the setting's for the main view, OFF for the others, for debug views showing
        // exact values and for the path tracer
        aa_mode_e aa_mode = aa_mode_e::OFF;
        // the geometry's offset this frame in pixels, +y down (a sample sits at pixel + 0.5 - jitter); zero without a
        // jittering AA mode
        vec2 jitter;
        // a scene camera entity's id + 1, 0 for a submitted view (history: another camera is a cut)
        u64 camera_key = 0;

        bool upscaled() const { return extent.width != output_extent.width || extent.height != output_extent.height; }
        // a second globals slot for what is drawn after the resolve (find_overlay_globals_offset)
        bool overlay_globals() const { return jitter.x != 0.0f || jitter.y != 0.0f || upscaled(); }
    };

    // an image a view is rendered into: the swapchain or a target sampled by id (get_target_texture_id)
    struct output_target_t
    {
        u32 target_hash = 0;
        VkExtent2D extent{};
        u32 view_hash = MAIN_VIEW;
        // submit_canvas's: no view, its view_hash is its own hash
        bool canvas = false;
    };

    // after init_context
    void init();
    void reset_assets();
    void shutdown();
    // the frame's graphs (stats provider)
    void write_stats(u32 view_hash, stats::sink_t& out);

    // waits for the frame slot, acquires the swapchain image (vsync wait under FIFO)
    // called before input so the frame shows post-wait input
    void begin();
    // the world's render scene; producers still get its registry (editor drawing)
    void render(world_t& world);
    void on_window_resized();

    // the main view's output size as the window sees it (last submitted); the scene cameras' aspect
    TAU_ENGINE_API VkExtent2D logical_extent();
    // the same for the next render(): an output submitted for it already counts
    VkExtent2D next_extent();

    // outputs, submitted for the next render(): each shows one view at its extent ({0, 0}: the swapchain's); none
    // submitted: the swapchain (headless: 1280x720) shows the main view. A view no output shows is not rendered
    TAU_ENGINE_API void submit_output_target(u32 target_hash, VkExtent2D extent, u32 view_hash = MAIN_VIEW);
    // an output without a view for the next render(): cleared to nothing, ui::draw goes over it by its hash; its
    // colours are premultiplied
    TAU_ENGINE_API void submit_canvas(u32 target_hash, VkExtent2D extent);
    // the output target's sampled id from the last frame
    TAU_ENGINE_API u32 get_target_texture_id(u32 name_hash);

    // MAIN_VIEW replaces the scene's active camera
    TAU_ENGINE_API void submit_view(u32 name_hash, const view_desc_t& desc);
    TAU_ENGINE_API void set_view_debug_view(u32 view_name_hash, debug_view_e debug_view);
    // how much the view runs (settings.h); FULL unless set
    TAU_ENGINE_API void set_view_level(u32 view_name_hash, view_level_e level);
    // the view's next frame keeps nothing of this one (a camera cut)
    TAU_ENGINE_API void cut_view(u32 view_name_hash);
    // the view's camera was carried by a rigid transform since its last frame (a teleport through a view link: the
    // link's through): its next frame keeps its histories, last frame's camera carried along. The main view from the
    // scene's camera: entity::teleport
    TAU_ENGINE_API void rebase_view(u32 view_name_hash, const mat4& carry);
    TAU_ENGINE_API void set_view_post_processing(u32 view_name_hash, bool enabled);
    // ui::draw's lists over the view; on unless set
    TAU_ENGINE_API void set_view_ui(u32 view_name_hash, bool shown);
    bool view_ui(u32 view_name_hash);

    // the view's globals in set 1 (dynamic offset); false: no such view this frame
    TAU_ENGINE_API bool find_view_globals_offset(u32 view_name_hash, u32& out);
    // the same without the jitter (projection, view_proj, the inverse; jitter 0) and at the output size (render_size,
    // pixel_spread, lod_size): for overlays drawn after the anti-aliasing; a view without jitter or upscaling: its
    // globals
    TAU_ENGINE_API bool find_overlay_globals_offset(u32 view_name_hash, u32& out);
    // the view's globals as filled this frame (host copy); null: no such view
    TAU_ENGINE_API const gpu::GlobalData* find_view_globals(u32 view_name_hash);
    // 0: the main view (what passes outside the views bind); a missing view: the frame's first
    TAU_ENGINE_API u32 view_globals_offset(u32 view_name_hash);
    // seconds, smoothed over ~20 frames
    f32 frame_dt();
    // what histories kept in seconds divide by: frame_dt(), at most 1/144 s (slower frame rates keep 144 Hz's frame
    // counts), or 1 / measure's history rate
    f32 history_dt();
    // frames rendered so far (this frame's number while recording)
    u64 frame_number();
    // the screen noise and jitter sequence's frame (GlobalData.noise_frame), 0 again after restart_noise
    u32 noise_frame();
    void restart_noise();

    // what a slot that was never bound gets, and what a failed load gets instead of nothing
    struct fallbacks_t
    {
        asset_t<texture_t> default_tex;
        asset_t<texture_t> texture;
        asset_t<mesh_t> mesh;
        asset_t<material_t> material;
        asset_t<material_t> default_material;
        asset_t<material_t> pending_material;
    };
    const fallbacks_t& fallbacks();

    // the frame's lighting as lit: the scene's with the main view's settings and debug switches applied, resolved once
    // at the frame's start; a module keeps the version it built for and compares it, not the fields
    struct lighting_inputs_t
    {
        // the directional light, zero when invalid or switched off
        bool dir_light = false;
        bool dir_light_shadows = false;
        vec3 dir_light_direction;
        vec3 dir_light_color;
        f32 dir_light_cos = 1.0f;
        vec3 sky_radiance;
        f32 sky_rotation = 0.0f;
        // sky::version(): the HDRI's derived data
        u64 sky_version = 0;
        bool local_lights = false;
        bool decal_lights = false;
        // off: the light grid lists every light in every cell (its culling checked)
        bool light_grid_culling = true;
        f32 ambient_scale = 0.0f;
        // lights per hit shade with a shadow test (gi.cache_shadowed_lights)
        u32 shadowed_lights = 0;
        // the screen's untested shares a ray per pixel (shadows.untested_rays); > 0: a hit's budget takes lights
        // without faces
        u32 untested_rays = 0;
        // changes with any field above
        u64 version = 0;

        bool operator==(const lighting_inputs_t&) const = default;
    };

    // how far the lighting moved from a to b as a share of a full change, 0..1: 1 for a switch (a light or a feature
    // on / off, the HDRI), a relative irradiance change of 5 % or a light turned 0.05 degrees (by its share of the
    // light); 0 exactly for equal inputs. A module that keeps the inputs it last saw eases its history by it (the
    // version: any change at all)
    f32 lighting_change(const lighting_inputs_t& a, const lighting_inputs_t& b);

    // a world's data this frame, around its first view: written by the world passes before its views read them. The
    // frame's world (main) has all of it; another world has its tables, sky and light grid, the rest invalid
    struct world_targets_t
    {
        // the view whose globals the world passes bind: the main view, another world's first view
        u32 main_view = 0;
        // the frame's world (render's)
        bool main = false;
        // that view's settings (a frame without views: the FULL level's)
        const view_settings_t* settings = nullptr;
        const lighting_inputs_t* lighting = nullptr;
        // how much it changed lately (lighting_change), less every frame: 0 once the GI has followed
        f32 light_settling = 0.0f;
        // the scene tables after their builds, instances invalid without a scene (use_tables)
        struct tables_t
        {
            graph::buffer_h instances;
            graph::buffer_h parts;
            graph::buffer_h materials;
        } tables;
        // the point/spot lights and their grid around the main view (light_grid.h), count 0: none
        struct lights_t
        {
            graph::buffer_h records;
            graph::buffer_h shapes;
            // the records at their average (flicker_t)
            graph::buffer_h steady;
            graph::buffer_h grid;
            // float per slot (LightRefs.clearance)
            graph::buffer_h clearance;
            vec3 center;
            u32 count = 0;
            u32 flags = 0;
            // LightRefs.untested_rays
            u32 untested_rays = 0;
        } lights;
        // the local lights' shadow atlas (light_shadows.h): invalid while no light reads it
        struct local_shadows_t
        {
            graph::image_h atlas;
            // (min, max) per TAU_LIGHT_SHADOW_MINMAX_CELL^2 texels
            graph::image_h minmax;
        } local_shadows;
        // the HDRI sky's derived data (sky.h): invalid with a constant sky
        struct sky_t
        {
            // GGX-prefiltered cube, TAU_SKY_SPECULAR_MIPS levels
            graph::image_h specular;
            // SkySH
            graph::buffer_h sh;
            // the HDRI cube's sampled id and face size, (cos, sin) of its rotation
            u32 cube_id = 0;
            u32 size = 0;
            vec2 rotation = {1.0f, 0.0f};
        } sky;
        // the GI's world data (gi.h): invalid without it this frame (GI off, no scene)
        struct gi_t
        {
            graph::buffer_h probe_state;
            graph::buffer_h cache;
            // the probes' atlas (TAU_GI_ATLAS_*)
            graph::image_h irradiance;
            graph::image_h visibility;
            // this frame's
            graph::buffer_h hits;
            graph::buffer_h counters;
            graph::buffer_h jobs;
            graph::buffer_h job_bin;
            graph::buffer_h job_order;
            // per job (gi.bounce_rays > 0): its traced bounce
            graph::buffer_h bounce;
            // per entry (persistent), the entries claimed this frame
            graph::buffer_h claims;
            graph::buffer_h requests;
            // the main view's gather rays that want their cell, written by its gather for the next frame (persistent);
            // invalid: none
            graph::buffer_h wanted;
            // how much the lighting changed this frame (lighting_change): the screen history eases by it
            f32 light_change = 0.0f;
        } gi;
        // the reflection probes ready this frame (reflection_probes.h), binned around the main view; count 0: none
        struct refl_probes_t
        {
            graph::buffer_h grid;
            u32 count = 0;
        } refl_probes;
    };

    // one view's targets; the main view's are also the world passes' input (its cascades, decals and fog grid)
    struct view_targets_t
    {
        render_view_t view;
        // the world it shows: its registry is the producers'
        world_t* world = nullptr;
        // what the view renders with this frame: read these, not settings::get()
        const view_settings_t* settings = nullptr;
        debug_view_e debug_view = DEFAULT_DEBUG_VIEW;
        // the main view (MAIN_VIEW, or the frame's world's first)
        bool main = false;
        // drawn, overlays over it: the swapchain or the output target
        graph::image_h final_output;
        bool final_is_swapchain = false;
        // the lit HDR (pre-exposed), or a debug view
        graph::image_h scene_color;
        graph::image_h scene_depth;
        // scene_color before transparent surfaces or particles drew over it, kept where the anti-aliasing reads it
        // (aa::reads_opaque) and they drew; else invalid
        graph::image_h opaque_color;
        // scene_color is a copy made for them (transparency.cpp)
        bool composite = false;
        // particles drew: scene_color's alpha is the share of it they left uncovered (1 everywhere else)
        bool covered = false;
        // R32_UINT visible cluster << 7 | triangle, TAU_VIS_NONE where nothing was drawn
        graph::image_h vis;
        // uint2 per visible cluster: instance, meshlet | lod << 27 | phase << 30
        graph::buffer_h vis_clusters;
        // the resolve's per-class tile lists (TAU_VIS_TILES_*, VisResolveParams); tiles invalid: no resolve this view
        struct vis_tiles_t
        {
            graph::buffer_h tiles;
            u32 max_tiles = 0;
            // the classless list = the class count
            u32 plain_list = 0;
            // the sets of lists (TAU_VIS_SETS): more for the tiles a decal touches, those that show what sways
            bool decal_lists = false;
            bool sway_lists = false;
        } vis_tiles;
        // the decals binned around the view (visbuffer.h), count 0: none; for ray contexts beside the resolve
        decals::view_t decals;
        // the main view's regions this frame (regions.h): R8_UINT region id per pixel (0: the view's own), RegionCount
        // per region, the ViewRegion table; ids invalid: none. prev: last frame's ids (invalid: none, or no history)
        struct regions_t
        {
            graph::image_h ids;
            graph::image_h prev;
            graph::buffer_h counts;
            VkDeviceAddress table = 0;
            u32 count = 0;
        } regions;
        // per region id - 1 its own world grids around its camera (regions.h region_t::grids), each built by its module
        // after the view's; invalid: it reads the view's (GlobalData.region_grids)
        struct region_grids_t
        {
            graph::buffer_h lights;
            graph::buffer_h decals;
            graph::buffer_h probes;
            vec3 center;
        };
        std::array<region_grids_t, TAU_REGIONS_MAX> region_grids;
        // the view's history this frame (history::persistent_pair declares its pairs)
        history::history_t history;
        // the view's last frame's targets (parity pairs); read them only when history.valid
        struct prev_t
        {
            graph::image_h depth;
            graph::image_h normal;
            // the lit HDR at last frame's exposure (GlobalData.prev_exposure); none when last frame drew a debug view
            // over it or the history is not valid
            graph::image_h color;
        } prev;
        // tau_gbuffer.slang; the depth is scene_depth
        struct gbuffer_t
        {
            graph::image_h albedo;
            graph::image_h normal;
            graph::image_h material;
            graph::image_h emissive;
            graph::image_h motion;
        } gbuffer;
        // the directional light cascades (dir_light_shadows.h): invalid without them
        struct dir_light_t
        {
            graph::image_h atlas;
            // gpu::DirLightCascades, this frame's
            VkDeviceAddress cascades = 0;
            // PCSS: the atlas's min / max pyramid (TAU_DIR_LIGHT_MINMAX_LEVELS mips)
            graph::image_h minmax;
            // PCSS: the filtered visibility the lighting reads, x (dir_light_shadow_filter.h); invalid: the inline PCF
            graph::image_h vis;
            // the view regions' own cascades (shadows.region_cascades) by region id - 1; invalid: none
            struct region_maps_t
            {
                graph::image_h atlas;
                VkDeviceAddress cascades = 0;
                graph::image_h minmax;
            } regions[TAU_REGIONS_MAX];
            u32 region_count = 0;
        } dir_light;
        // the GI's screen side (gi_screen.h): at gather resolution the gather (GatherTexel), its aux word and the
        // denoised gather, at full resolution the GI (RGBA16F E / pi pre-exposed | frame count) and its side word (spec
        // ratio | near-field obscurance | moving share, gi_upscale.slang); invalid without it this frame
        struct gi_screen_t
        {
            graph::image_h gather;
            graph::image_h aux;
            graph::image_h denoised;
            graph::image_h gi;
            graph::image_h side;
            // the directional occlusion (gi_occlusion.h) at 1 / occlusion_scale: RG16F visibility (r), R32_UINT its
            // guide; invalid when off
            graph::image_h occlusion;
            graph::image_h occlusion_guide;
            u32 occlusion_scale = 0;
            u32 scale = 0;
            // the lit image's ambient reads the raw gather (its view)
            bool lit_from_gather = false;
        } gi_screen;
        // the traced reflections (reflections.h): RGBA16F radiance pre-exposed | frame count; invalid without them
        // this frame
        struct reflections_t
        {
            graph::image_h out;
            f32 rough_max = 0.0f;
            f32 metal_rough_max = 0.0f;
            f32 fade = 0.0f;
        } reflections;
        // the volumetric fog (volumetrics.h): the froxel grid is the main view's; grid false: no froxels in this view
        // this frame (the medium may still dim the directional light and the GI's rays)
        struct fog_t
        {
            // RGBA16F 3D: (in-scatter x exposure, transmittance) to each slice's far boundary
            graph::image_h integrated;
            // the lit froxels (in-scatter x exposure, extinction): this frame's history
            graph::image_h lit;
            // FROXEL_GI_DIV coarser: the GI's radiance SH per channel, the source function (persistent: the GI's
            // world passes read last frame's before the froxels write it)
            graph::image_h gi_sh[3];
            graph::image_h source;
            // the per-pixel lights (fog_lights.slang) after volumetrics::apply wrote them, else invalid
            graph::image_h lights;
            graph::image_h lights_depth;
            // the dense volumes' march (fog_dense.slang) after volumetrics::apply wrote it, else invalid
            graph::image_h dense_scatter;
            graph::image_h dense_depth;
            // with view regions: the per-pixel lights' texels' regions (R8_UINT), else invalid
            graph::image_h lights_region;
            bool grid = false;
        } fog;
    };

    // what a frame producer sees once every view is recorded
    struct frame_targets_t
    {
        // invalid when headless
        graph::image_h swapchain;
        // a view's output is the swapchain (drawn already)
        bool swapchain_drawn = false;
        // the output targets the views drew and the canvases, sampled by the UI (get_target_texture_id)
        std::span<const graph::image_h> outputs;
    };

    // a pass reading the scene tables (instances, mesh parts, material rows): every ray query (its alpha test,
    // tau_trace.slang), a surface rebuilt from an instance. The TLAS orders its own build
    TAU_ENGINE_API void use_tables(graph::graph_t& g, graph::pass_h pass, const world_targets_t& w);
    // a pass whose region pixels read their regions' own grids (view_targets_t::region_grids, built so far)
    void use_region_grids(graph::graph_t& g, graph::pass_h pass, const view_targets_t& t);

    // the scene depth for passes drawing onto the output (overlays): scene_depth, or its nearest copy at the output
    // size where the view upscales (one a view and frame)
    TAU_ENGINE_API graph::image_h output_depth(graph::graph_t& g, const view_targets_t& v);

    // in each view at its order: below FEATURE_ORDER_LIGHTING between the G-buffer and the lighting, below
    // FEATURE_ORDER_AFTER_POST before post, the rest after; same name replaces. Its passes and persistent resources
    // are in a graph scope of its name (the GPU timers' row, their memory category); the name is kept while registered
    using producer_fn_t = void (*)(graph::graph_t& g, const world_targets_t& w, const view_targets_t& v,
                                   ecs::registry_t& reg);
    TAU_ENGINE_API void register_producer(const char* name, i32 order, producer_fn_t fn);

    // once a frame after every view, in order (the UI over the swapchain); same name replaces, a scope as above
    using frame_producer_fn_t = void (*)(graph::graph_t& g, const frame_targets_t& f, ecs::registry_t& reg);
    TAU_ENGINE_API void register_frame_producer(const char* name, i32 order, frame_producer_fn_t fn);

    // TAU_RENDER_FEATURE's registrar: a view producer or a frame producer by the function's type
    struct feature_registrar_t
    {
        feature_registrar_t(const char* name, i32 order, producer_fn_t fn) { register_producer(name, order, fn); }
        feature_registrar_t(const char* name, i32 order, frame_producer_fn_t fn)
        { register_frame_producer(name, order, fn); }
    };
} // namespace tau::renderer::frame

// after the producer: TAU_RENDER_FEATURE(draw_outlines, tau::renderer::FEATURE_ORDER_OVERLAY); named after the function
// (the same name replaces), a game library's go at its unload
#define TAU_RENDER_FEATURE(fn, order)                                                                                  \
    static const tau::renderer::frame::feature_registrar_t TAU_CAT(tau_render_feature_, __COUNTER__)(#fn, order, &fn)
