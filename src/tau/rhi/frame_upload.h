#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

namespace tau::renderer
{
    // host data the gpu reads this frame, by device address
    TAU_ENGINE_API VkDeviceAddress upload_frame_data(const void* data, u64_t size);

    struct frame_upload_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceAddress address = 0;
    };
    // the same, as a copy source for this frame's command buffer
    TAU_ENGINE_API frame_upload_t upload_frame_buffer(const void* data, u64_t size);

    namespace frame_upload
    {
        void reset(u32_t frame_slot);
        void shutdown();
    } // namespace frame_upload
} // namespace tau::renderer
