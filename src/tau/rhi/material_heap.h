#pragma once

#include "tau/defines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

// material data in one buffer read through its device address + an offset per material
// no cap: it doubles at a frame boundary (headroom), or at once when an allocation does not fit
namespace tau::renderer::material_heap
{
    void init(u32_t initial_size);
    void shutdown();

    // a block: its offset (what a material row stores) and its size class
    struct material_block_h
    {
        u32_t offset = BINDLESS_NULL_HANDLE;
        u32_t size_class = 0;

        bool valid() const { return offset != BINDLESS_NULL_HANDLE; }
    };

    // any thread: a new block holding `data`, never written again (a change takes a new block, the GPU may still read
    // the old one); invalid: too large, or no memory (logged)
    TAU_ENGINE_API material_block_h allocate(const void* data, u32_t size);
    // reused once the GPU finished the frame being recorded
    TAU_ENGINE_API void free(material_block_h block);
    // blocks allocated since start: whatever was derived from material parameters compares it
    TAU_ENGINE_API u64_t version();

    // changes when the heap grows: read it per frame / per draw, never keep it
    TAU_ENGINE_API VkDeviceAddress address();

    // frame boundary, before recording
    void begin_frame();

    struct stats_t
    {
        u32_t capacity = 0;
        u32_t used = 0;
        u32_t grown = 0;
    };
    stats_t stats();
} // namespace tau::renderer::material_heap
