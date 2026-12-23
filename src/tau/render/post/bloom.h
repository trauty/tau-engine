#pragma once

#include "tau/defines.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

// light bleeding around what is bright (bloom.slang): the HDR blurred over a chain of levels from a quarter of its size
// down, mixed into it by the final pass. No threshold: every pixel gives the same share, so the mean brightness stays
namespace tau::renderer::bloom
{
    void init();
    void shutdown();

    // pixels per texel of the first level
    constexpr u32 TEXEL = 4;

    // the levels' mix, the HDR's size / TEXEL (rounded up, `size`; the image is padded past it); none: off
    struct result_t
    {
        graph::image_h image;
        VkExtent2D size = {};
    };
    result_t build(graph::graph_t& g, graph::image_h hdr, const view_bloom_t& bloom, u32 view_hash);
} // namespace tau::renderer::bloom
