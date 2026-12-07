#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"

// depth pyramids (hiz.slang): each level the farthest or the closest depth of the 2x2 texels above, the first level
// half the depth's size, sizes rounding up. The culling's occlusion test takes the farthest, the screen-space
// reflections' march the closest
namespace tau::renderer::hiz
{
    void init();
    void shutdown();

    // the levels from half of `extent` down to 1x1, at most max_mips
    u32_t mip_count(VkExtent2D extent, u32_t max_mips);
    // the pyramid image's size: Vulkan's levels round down, so the base is padded until each of `mips` levels holds
    // the rounded-up size (the padding is never written or read)
    VkExtent2D image_extent(VkExtent2D extent, u32_t mips);
    // records the reduction of `depth` (`extent`) into the first `mips` levels of `hiz`, a barrier between its
    // dispatches; the pass uses depth SAMPLED and hiz STORAGE_READ_WRITE
    void record(const graph::record_ctx_t& rc, graph::image_h depth, graph::image_h hiz, u32_t mips, VkExtent2D extent,
                bool closest, u32_t view_hash);
} // namespace tau::renderer::hiz
