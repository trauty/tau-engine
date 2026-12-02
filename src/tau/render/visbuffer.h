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

    // what a pass's rays leaving the G-buffer's surface read their drawn level from (tau_lighting.slang DrawnLod):
    // the visibility buffer and its clusters; invalid: level 0
    struct drawn_lod_t
    {
        graph::image_h vis;
        graph::buffer_h clusters;
    };
    drawn_lod_t drawn_lod(const frame::targets_t& t);
    // the pass reads them and the tables they name; nothing without them
    void use_drawn_lod(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t);
    // after compile: the shader's storage id and address, 0: level 0
    u32_t drawn_lod_vis(const graph::graph_t& g, const drawn_lod_t& d);
    u64_t drawn_lod_clusters(const graph::graph_t& g, const drawn_lod_t& d);

    // a 1x1 R32_UINT image with the instance slot under the pixel (~0: none) once its pass ran; invalid without a
    // visibility buffer or outside it
    TAU_ENGINE_API graph::image_h pick(graph::graph_t& g, const frame::targets_t& t, u32_t x, u32_t y);
} // namespace tau::renderer::visbuffer
