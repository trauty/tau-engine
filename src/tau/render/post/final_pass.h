#pragma once

#include "tau/defines.h"
#include "tau/render/post/bloom.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

// the image a view shows (final_pass.slang): the pre-exposed HDR graded, tonemapped and sRGB-encoded into a 10-bit
// display image, then quantised with the grain and a triangular dither into the final output; no exposure here, the
// HDR holds it (exposure.h)
namespace tau::renderer::final_pass
{
    void init();
    void shutdown();

    // the display image (RGB10A2, sRGB-encoded) from the HDR and its bloom: what SMAA and the display effects read;
    // raw: a debug view's values, clamped and encoded only
    graph::image_h build_final(graph::graph_t& g, graph::image_h hdr, const bloom::result_t& bloom,
                               const view_profile_t& profile, u32 view_hash, bool raw);
    // the display image with the grain and the dither into the final output
    void build_output(graph::graph_t& g, graph::image_h display, graph::image_h output, const view_profile_t& profile,
                      u32 view_hash, bool raw);
} // namespace tau::renderer::final_pass
