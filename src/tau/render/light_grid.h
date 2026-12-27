#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// the world light grid (light_grid.slang): the point/spot lights binned into camera-centred cascades around the main
// view (another world's: its first view), rebuilt every frame; a probe capture's around its point (build_at), a far
// view region's around its camera (build_regions)
namespace tau::renderer::light_grid
{
    void init();
    void shutdown();

    // after the scene's tables, before any reader: into w.lights around center (count 0: no local lights, the
    // readers skip them)
    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* scene, const vec3& center);
    // after build: w.lights in a grid around another centre (a probe capture's point), the records shared; no stats
    frame::world_targets_t::lights_t build_at(graph::graph_t& g, const frame::world_targets_t& w, const vec3& center);
    // the same in a grid that stays over frames (a probe's faces, one per frame): built when `start`, else only when it
    // is gone or the light slots changed
    frame::world_targets_t::lights_t build_kept(graph::graph_t& g, const frame::world_targets_t& w, const vec3& center,
                                                bool start);
    // after build, the main view's: t.region_grids reset, each region with grids of its own (regions.h
    // region_t::grids) a grid around its camera there (the decal and probe modules add theirs later)
    void build_regions(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t);

    // after the G-buffer: which lights of its cells reach each tile of the view's pixels (cs_light_tiles); invalid: few
    // lights, or the grid's culling is off (with a list to fill: every light in every tile). rays: a list
    // (tau_lists.slang) of the tiles where a light may take a shadow ray, invalid: not listed; untested: the lights'
    // untested shares take rays
    graph::buffer_h build_tiles(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
                                graph::buffer_h rays, bool untested);

    // at record time
    gpu::LightRefs refs(const graph::graph_t& g, const frame::world_targets_t::lights_t& l);
    // the lights at their average instead of now (flicker_t): for what keeps light over frames
    gpu::LightRefs steady_refs(const graph::graph_t& g, const frame::world_targets_t::lights_t& l);
    // a reader's pass
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::lights_t& l);

    // the slots the newest build walked (0: none); its cells' stats: the world grids' provider
    u32 slots();
} // namespace tau::renderer::light_grid
