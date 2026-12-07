#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

#include <vector>

// uploads on the transfer queue, on their own timeline: an upload has completed when upload_* returns
// the graphics queue acquires what was uploaded at its next submit (submit::graphics)
namespace tau::renderer::transfer
{
    void init();
    void shutdown();

    // a region of the persistent staging ring (or its own buffer when larger than the ring)
    struct staging_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        u8_t* data = nullptr;
        VkDeviceSize size = 0;
        u64_t id = 0;
        // only for an upload larger than the ring
        VmaAllocation own_allocation = VK_NULL_HANDLE;
    };

    // any thread; waits while the ring is full
    TAU_ENGINE_API staging_t stage(VkDeviceSize size);
    // gives a region back unused (a failed upload)
    TAU_ENGINE_API void discard(const staging_t& staging);

    // any thread: the staged bytes into a whole buffer, for shader and acceleration structure build reads; returns
    // once the copy completed
    TAU_ENGINE_API void upload_buffer(const staging_t& staging, VkBuffer buffer, VkDeviceSize size);

    // any thread: the staged texels into regions of an image, left in SHADER_READ_ONLY_OPTIMAL; returns once the
    // copy completed
    TAU_ENGINE_API void upload_image(const staging_t& staging, VkImage image, const VkImageSubresourceRange& range,
                                     const VkBufferImageCopy* regions, u32_t count);

    // main thread, at a graphics submit: the ownership acquires of completed uploads; returns the value the submit
    // waits for (0: none)
    u64_t take_acquires(std::vector<VkImageMemoryBarrier>& images, std::vector<VkBufferMemoryBarrier>& buffers);

    VkSemaphore timeline();
    u64_t completed();
} // namespace tau::renderer::transfer
