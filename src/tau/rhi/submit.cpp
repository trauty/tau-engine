#include "submit.h"

#include "tau/rhi/context.h"
#include "tau/rhi/transfer.h"

#include <vector>

namespace tau::renderer::submit
{
    namespace
    {
        // reused: no allocation once grown
        std::vector<VkImageMemoryBarrier> g_images;
        std::vector<VkBufferMemoryBarrier> g_buffers;
    } // namespace

    void graphics(const graphics_t& s)
    {
        // taken at submit: anything the recording saw finished uploading before this
        const u64_t upload_value = transfer::take_acquires(g_images, g_buffers);
        const bool acquires = !g_images.empty() || !g_buffers.empty();
        if (acquires)
        {
            const VkCommandBufferBeginInfo begin = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            VK_CHECK(vkBeginCommandBuffer(s.prologue, &begin));
            vkCmdPipelineBarrier(s.prologue, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                 0, nullptr, static_cast<u32_t>(g_buffers.size()), g_buffers.data(),
                                 static_cast<u32_t>(g_images.size()), g_images.data());
            VK_CHECK(vkEndCommandBuffer(s.prologue));
        }

        VkSemaphore waits[2];
        u64_t wait_values[2];
        VkPipelineStageFlags wait_stages[2];
        u32_t wait_count = 0;
        if (s.wait != VK_NULL_HANDLE)
        {
            waits[wait_count] = s.wait;
            wait_values[wait_count] = 0;
            wait_stages[wait_count++] = s.wait_stage;
        }
        if (upload_value > 0)
        {
            waits[wait_count] = transfer::timeline();
            wait_values[wait_count] = upload_value;
            wait_stages[wait_count++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        }

        VkSemaphore signals[2];
        u64_t signal_values[2];
        u32_t signal_count = 0;
        if (s.signal != VK_NULL_HANDLE)
        {
            signals[signal_count] = s.signal;
            signal_values[signal_count++] = 0;
        }
        if (s.render_value > 0)
        {
            signals[signal_count] = ctx.timeline_semaphore;
            signal_values[signal_count++] = s.render_value;
        }

        const VkCommandBuffer cmds[2] = {s.prologue, s.cmd};
        const VkTimelineSemaphoreSubmitInfo timeline_info = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = wait_count,
            .pWaitSemaphoreValues = wait_values,
            .signalSemaphoreValueCount = signal_count,
            .pSignalSemaphoreValues = signal_values,
        };
        const VkSubmitInfo info = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &timeline_info,
            .waitSemaphoreCount = wait_count,
            .pWaitSemaphores = waits,
            .pWaitDstStageMask = wait_stages,
            .commandBufferCount = acquires ? 2u : 1u,
            .pCommandBuffers = acquires ? cmds : cmds + 1,
            .signalSemaphoreCount = signal_count,
            .pSignalSemaphores = signals,
        };
        VK_CHECK(vkQueueSubmit(ctx.graphics_queue, 1, &info, s.fence));
    }
} // namespace tau::renderer::submit
