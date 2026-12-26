#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }
namespace tau::renderer::frame { struct view_targets_t; } // namespace tau::renderer::frame

// decals (tau_decals.slang): decal_t entities as dense records in draw order, binned per view into a camera-centred
// world grid (decal_grid.slang) that every context blending decals reads; a probe capture bins them around its point,
// a far view region around its camera
namespace tau::renderer::decals
{
    void init();
    void shutdown();

    // the scene's records, after the renderers' sync (an attached decal names its parent's slots)
    void sync(render_scene_t& scene, ecs::registry_t& reg);

    struct view_t
    {
        graph::buffer_h records;
        graph::buffer_h bounds;
        graph::buffer_h grid;
        u32 first = 0;
        // 0: no decals, nothing added
        u32 count = 0;
        // the grid's centre: every reader's cell lookup (not the reader's camera: a view region reads the view's grid
        // unless it has its own, build_regions)
        vec3 center;
    };
    // the grid around the view's camera (center)
    view_t build(graph::graph_t& g, const render_scene_t& scene, u32 view_hash, const vec3& center);
    // view's decals in a grid around another centre (a probe capture's point): no stats
    view_t build_at(graph::graph_t& g, const view_t& view, u32 view_hash, const vec3& center);
    // the same in a grid that stays over frames (light_grid.h build_kept)
    view_t build_kept(graph::graph_t& g, const view_t& view, u32 view_hash, const vec3& center, bool start);
    // after build, the main view's: each region with grids of its own (regions.h region_t::grids) view's decals around
    // its camera into t.region_grids
    void build_regions(graph::graph_t& g, const view_t& view, frame::view_targets_t& t);
    // view as a region reads it: its own grid where it has one
    view_t of_region(const view_t& view, const frame::view_targets_t& t, u32 region);
    // at record time
    gpu::DecalRefs refs(const graph::graph_t& g, const view_t& view);
    void use(graph::graph_t& g, graph::pass_h pass, const view_t& view);
} // namespace tau::renderer::decals
