#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// decals (tau_decals.slang): decal_t entities as dense records in draw order, binned per view into a camera-centred
// world grid (decal_grid.slang) that every context blending decals reads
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
        u32_t first = 0;
        // 0: no decals, nothing added
        u32_t count = 0;
    };
    // the grid around the view's camera
    view_t build(graph::graph_t& g, const render_scene_t& scene, u32_t view_hash);
    // at record time
    gpu::DecalRefs refs(const graph::graph_t& g, const view_t& view);
    void use(graph::graph_t& g, graph::pass_h pass, const view_t& view);
} // namespace tau::renderer::decals
