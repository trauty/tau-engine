#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// the visibility buffer: GPU culling (geometry_cull) and a mesh shader prepass per cull bucket write depth and, per
// pixel, `visible cluster << 7 | triangle` (vis_prepass.slang); the vis debug views read it
namespace tau::renderer::visbuffer
{
    void init();
    void shutdown();

    TAU_ENGINE_API bool is_vis_view(frame::debug_view_e view);
    // the view's t.vis, t.vis_clusters and t.scene_depth; false: nothing drawn, the depth is left to the caller
    bool build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               frame::debug_view_e view);
} // namespace tau::renderer::visbuffer
