#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

// every graphics queue submit: the ownership acquires of completed uploads first, in the same batch
namespace tau::renderer::submit
{
    struct graphics_t
    {
        // ended
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        // reset, from a graphics pool; recorded only when acquires are pending
        VkCommandBuffer prologue = VK_NULL_HANDLE;
        // a swapchain acquire
        VkSemaphore wait = VK_NULL_HANDLE;
        VkPipelineStageFlags wait_stage = 0;
        // a swapchain release
        VkSemaphore signal = VK_NULL_HANDLE;
        // 0: the render timeline is not signalled
        u64_t render_value = 0;
        VkFence fence = VK_NULL_HANDLE;
    };

    // main thread
    TAU_ENGINE_API void graphics(const graphics_t& s);
} // namespace tau::renderer::submit
