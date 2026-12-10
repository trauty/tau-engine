#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

#include <source_location>
#include <vector>

// uploads on the transfer queue's own timeline; nothing uses a destination before completed() reaches its value
// (loaders: assets::await_upload); graphics acquires it at its next submit
namespace tau::renderer::transfer
{
    void init();
    void shutdown();

    // ring region, or its own buffer when larger; move-only: dropped without an upload, its region is discarded
    struct TAU_ENGINE_API staging_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        u8_t* data = nullptr;
        VkDeviceSize size = 0;
        u64_t id = 0;
        VmaAllocation own_allocation = VK_NULL_HANDLE;

        staging_t() = default;
        staging_t(staging_t&& other) noexcept;
        staging_t& operator=(staging_t&& other) noexcept;
        staging_t(const staging_t&) = delete;
        staging_t& operator=(const staging_t&) = delete;
        ~staging_t();
    };

    // any thread; waits while the ring is full (a wait over a second names the oldest pending region's caller)
    TAU_ENGINE_API staging_t stage(VkDeviceSize size, std::source_location caller = std::source_location::current());

    // any thread, no wait: the copy's timeline value; images end in SHADER_READ_ONLY_OPTIMAL
    [[nodiscard]] TAU_ENGINE_API u64_t upload_buffer(staging_t&& staging, VkBuffer buffer, VkDeviceSize size);
    [[nodiscard]] TAU_ENGINE_API u64_t upload_image(staging_t&& staging, VkImage image,
                                                    const VkImageSubresourceRange& range,
                                                    const VkBufferImageCopy* regions, u32_t count);
    TAU_ENGINE_API void wait(u64_t value);

    // main thread, at a graphics submit; the value it waits for (0: none)
    u64_t take_acquires(std::vector<VkImageMemoryBarrier>& images, std::vector<VkBufferMemoryBarrier>& buffers);

    VkSemaphore timeline();
    TAU_ENGINE_API u64_t completed();
} // namespace tau::renderer::transfer
