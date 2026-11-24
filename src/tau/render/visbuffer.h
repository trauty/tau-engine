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
    TAU_ENGINE_API bool is_gbuffer_view(frame::debug_view_e view);
    // the view's t.vis, t.vis_clusters, t.scene_depth and t.gbuffer; false: nothing drawn, the depth is left to the
    // caller
    bool build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               frame::debug_view_e view);

    // a 1x1 R32_UINT image with the instance slot under the pixel (~0: none) once its pass ran; invalid without a
    // visibility buffer or outside it
    TAU_ENGINE_API graph::image_h pick(graph::graph_t& g, const frame::targets_t& t, u32_t x, u32_t y);
} // namespace tau::renderer::visbuffer
