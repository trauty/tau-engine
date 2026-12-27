#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// volumetric fog (tau_fog.slang, froxels.slang, fog_apply.slang): the medium is the environment's height fog and the
// fog volumes; while one is in the main view or seen through its links (and for some frames after), a froxel grid
// around the view (the settings' cell count per slice split by the aspect, slices exponential to the environment's fog
// distance) is lit by the directional light, the local lights and the GI each frame at jittered points and blended over
// seconds, then integrated front to back and put over the lit image in a target of its own (the lit image stays the
// next frame's screen reuse source); past its far end the height fog and the volumes are taken analytically
// (unshadowed, the sky's mean radiance). The directional light and the local lights reaching a surface or a ray hit dim
// through the medium, the GI's rays through it are attenuated and take its light. The lights set to scatter per pixel
// (volumetrics.per_pixel) leave the grid's light pass: their in-scatter along each pixel's ray (fog_lights.slang, at
// 1 / per_pixel_scale resolution with its own history) is added by fog apply and, in front of them, by the transparent
// surfaces. The dense volumes (fog_dense.slang) are baked into density textures (again while animated) with their
// lights' transmittance in grids of their own, read by everything the medium reaches; the main view marches them per
// pixel (at 1 / dense_scale with its own history) over the grid, which leaves them to it (volumetrics.dense_per_pixel
// off: the grid takes them).
// Where the main view has regions (regions.h) a virtual grid beside it holds the fog as the main camera sees it through
// their links: per column the chain of the region its tile shows, a cell before the chain's first surface copied from
// the grid, the others lit in the world past the surfaces in front of them with a history of their own; the region
// pixels and the regions' views read it (region_fog), the medium past it in the world past each surface crossed.
// Off frees the grid: no fog then
namespace tau::renderer::volumetrics
{
    void init();
    void shutdown();

    // every frame, before any pass: no medium until begin (a frame without a main view has none)
    void begin_frame();
    // before the GI's world passes: this frame's medium and the main view's grid's persistent source (the GI's world
    // passes read last frame's)
    void begin(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& main,
               const render_scene_t* scene);
    // after the GI's world passes and the reflection probes, before the screen GI: the grid into main.fog
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& main);
    // after execute (also when the view graph did not run): dense bakes and grids that did not run are made again,
    // a source not written is not read as last frame's
    void commit(const graph::graph_t& g);
    // the dense media's animation time starts over (measure::start)
    void restart();
    // this frame, after begin: the lights take the medium's transmittance and some light the main view can see lit
    // (its range touches the frustum) reaches into the medium (a volume, or height fog): the lighting and the froxels
    // run their medium kernels
    bool lights_in_medium();
    // this frame, after begin: the medium holds dense volumes (the lighting's dense kernels)
    bool dense_media();
    // this frame, after begin: the GI's world rays go through a medium (their fog kernels)
    bool gi_rays();
    // this frame, after begin: the GI's world passes read the far sides' fog from last frame's virtual grid (the GI's
    // rays through the fog, FogData.region_source)
    bool region_source_prev();
    // after compile: GlobalData.fog of the view (the grid's view: the froxels, its per-pixel lights and march; the
    // others: the medium only, no fog over their image)
    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& v, gpu::GlobalData& globals);
    // after the grid's view's fill_globals: the FogData of its regions' pixels and views (the virtual grid in place of
    // the grid), 0 without regions this frame
    VkDeviceAddress region_fog();
    // a pass reading the grid after build (froxel_fog, froxel_gi_sh, froxel_source_current), and the per-pixel lights
    // and the march once they ran
    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& v);
    // a pass of a region's view reading region_fog's grid (its integrated fog and GI SH) after build
    void use_region_grid(graph::graph_t& g, graph::pass_h pass);
    // a pass whose rays run through the fog after build (fog_source: also its lights and their shadow maps); regions:
    // from region pixels too (region_fog's source)
    void use_rays(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& v, bool regions);
    // a pass reading only the integrated grid (froxel_fog, froxel_transmittance) and the medium
    void use_grid(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& v);
    // a pass reading the main view's source before build (the GI's world passes)
    void use_source(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& main);
    // a pass reading the medium (the dense volumes' textures and grids): every reader of the fog's density or the
    // lights' transmittance through it; use and use_source include it
    void use_media(graph::graph_t& g, graph::pass_h pass);
    // bumped whenever a dense volume's density or grids change (the path tracer starts over)
    u64 media_version();

    // after the lighting: the per-pixel lights (v.fog.lights) and the fog over v.scene_color into a target of its own
    // that the later passes read as v.scene_color (or its debug views); nothing without the view's grid (false)
    bool apply(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v);

    struct stats_t
    {
        // a medium this frame (the directional light dims on surfaces), the grid lit this frame
        bool medium = false;
        bool grid = false;
        u32 dims[3] = {};
        u32 volumes = 0;
        // light slots whose range reaches a volume; the medium kernels run (lights_in_medium)
        u32 lights_in_volumes = 0;
        bool lights_in_medium = false;
        // frames the grid's history has run in a row
        u32 history_frames = 0;
        // the lights scattering per pixel in the main view, their history pairs' bytes (0: freed)
        u32 pixel_lights = 0;
        u64 pixel_bytes = 0;
        // the grid's persistent bytes (history pair, source), 0: freed
        u64 bytes = 0;
        // the virtual grid's (the main view's regions: its history pair and column maps, this frame's integrated
        // froxels and GI SH), 0: none this frame
        u64 region_bytes = 0;
        f32 far = 0.0f;
        // the dense volumes, those baked / their grids built this frame, their textures' bytes; the march's and its
        // light's history pairs' bytes (0: freed)
        u32 dense = 0;
        u32 dense_baked = 0;
        u32 dense_grids = 0;
        u64 dense_bytes = 0;
        u64 march_bytes = 0;
    };
    // this frame's, as recorded
    stats_t stats();
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::volumetrics
