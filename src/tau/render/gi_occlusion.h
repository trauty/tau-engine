#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the screen GI's directional occlusion (gi_occlusion.slang): the contact detail the gather's blur loses. A horizon
// search in the depth buffer at 1/4 resolution (very high: 1/2, two slices per frame) and a temporal over half a
// second, into a visibility read through a surface-aware upsample (tau_gi_screen.slang's occlusion_at). The gather
// divides its rays' light by occlusion_factor(visibility) before the denoise, the lighting multiplies the diffuse GI by
// it after; the specular occlusion comes from the visibility. Off: neither (the gather's near-field obscurance on the
// reflection probes)
namespace tau::renderer::gi_occlusion
{
    void init();
    void shutdown();

    // within the screen GI's chain (gi_screen::build), before the gather: v.gi_screen.occlusion*. prev_gi: last frame's
    // full-res GI, invalid: none
    void build(graph::graph_t& g, frame::view_targets_t& v, graph::image_h prev_gi);
} // namespace tau::renderer::gi_occlusion
