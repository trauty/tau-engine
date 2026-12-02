#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the screen GI's directional occlusion (gi_occlusion.slang): a horizon search in the depth buffer at 1/4 resolution
// (very high: 1/2, two slices per frame), a temporal over half a second and a separable filter, into a visibility the
// lighting reads through a depth-aware upsample (tau_gi_screen.slang's occlusion_at): the diffuse GI x
// occlusion_diffuse(visibility), the specular occlusion from the visibility. Off: nothing (the specular occlusion from
// the gather's near-field obscurance)
namespace tau::renderer::gi_occlusion
{
    void init();
    void shutdown();

    // within the screen GI's chain (gi_screen::build): t.gi_screen.occlusion*
    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view);
    // its histories freed now (GI or the occlusion off); not in a frame that builds it
    void release(graph::graph_t& g);
} // namespace tau::renderer::gi_occlusion
