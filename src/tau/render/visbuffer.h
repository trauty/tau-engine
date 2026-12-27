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

    // the view's v.vis, v.vis_clusters, v.scene_depth and v.gbuffer, its debug view if it is one of these; false:
    // nothing drawn, the depth is left to the caller
    bool build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v,
               const render_scene_t* scene);

    // what a pass's rays leaving the G-buffer's surface read their drawn level from (tau_lighting.slang DrawnLod):
    // the visibility buffer and its clusters; invalid: level 0
    struct drawn_lod_t
    {
        graph::image_h vis;
        graph::buffer_h clusters;
    };
    drawn_lod_t drawn_lod(const frame::view_targets_t& v);
    // the pass reads them and the tables they name; nothing without them
    void use_drawn_lod(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w,
                       const frame::view_targets_t& v);
    // after compile: the shader's storage id and address, 0: level 0
    u32 drawn_lod_vis(const graph::graph_t& g, const drawn_lod_t& d);
    u64 drawn_lod_clusters(const graph::graph_t& g, const drawn_lod_t& d);

    // a TAU_VIS_PICK_WORDS x 1 R32_UINT image with the surface under the view's output pixel (its render pixel where
    // the view upscales) once its pass ran; invalid without a visibility buffer or outside it. A view link's pixels
    // pick its surface; clip_planes (scene::clip_planes): a clipped transparent instance is not picked where it is cut
    TAU_ENGINE_API graph::image_h pick(graph::graph_t& g, const frame::world_targets_t& w,
                                       const frame::view_targets_t& v, u32 x, u32 y, graph::buffer_h clip_planes);
} // namespace tau::renderer::visbuffer
