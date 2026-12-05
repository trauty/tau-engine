#pragma once

#include "tau/defines.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

// the image a view shows (final_pass.slang): the pre-exposed HDR graded, tonemapped and sRGB-encoded into a 10-bit
// display image, then quantised with the grain and a triangular dither into the final output; no exposure here, the
// HDR holds it (exposure.h)
namespace tau::renderer::final_pass
{
    void init();
    void shutdown();

    // raw: a debug view's values, clamped and encoded only
    void build(graph::graph_t& g, graph::image_h hdr, graph::image_h output, const view_profile_t& profile,
               u32_t view_hash, bool raw);
} // namespace tau::renderer::final_pass
