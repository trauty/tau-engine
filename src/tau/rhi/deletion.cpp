#include "deletion.h"

#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/material_heap.h"

#include <deque>
#include <mutex>

namespace tau::renderer::deletion
{
    namespace
    {
        std::mutex g_mutex;
        std::deque<entry_t> g_queue;

        void destroy(const entry_t& e)
        {
            const auto& h = e.handle;
            switch (e.kind)
            {
            case kind_e::IMAGE:
                if (h.image.view != VK_NULL_HANDLE) { vkDestroyImageView(ctx.device, h.image.view, nullptr); }
                if (h.image.image != VK_NULL_HANDLE)
                {
                    vmaDestroyImage(ctx.allocator, h.image.image, h.image.allocation);
                }
                break;
            case kind_e::BUFFER: vmaDestroyBuffer(ctx.allocator, h.buffer.buffer, h.buffer.allocation); break;
            case kind_e::IMAGE_VIEW: vkDestroyImageView(ctx.device, h.view, nullptr); break;
            case kind_e::PIPELINE: vkDestroyPipeline(ctx.device, h.pipeline, nullptr); break;
            case kind_e::SWAPCHAIN: vkDestroySwapchainKHR(ctx.device, h.swapchain, nullptr); break;
            case kind_e::SEMAPHORE: vkDestroySemaphore(ctx.device, h.semaphore, nullptr); break;
            case kind_e::BINDLESS:
                bindless::release(static_cast<bindless::kind_e>(h.bindless.kind), h.bindless.index);
                break;
            case kind_e::MATERIAL_RANGE: material_heap::release(h.range.offset, h.range.size); break;
            case kind_e::CALLBACK: h.callback.fn(h.callback.a, h.callback.b); break;
            case kind_e::ACCELERATION_STRUCTURE:
                vkDestroyAccelerationStructureKHR(ctx.device, h.accel.as, nullptr);
                vmaDestroyBuffer(ctx.allocator, h.accel.buffer, h.accel.allocation);
                break;
            }
        }
    } // namespace

    // one frame of slack: other threads read the value while a frame is being submitted
    u64_t render_value() { return ctx.timeline_value.load(std::memory_order_acquire) + 2; }

    void retire(const entry_t& e, u64_t value)
    {
        entry_t entry = e;
        entry.value = value != 0 ? value : render_value();
        std::scoped_lock lock(g_mutex);
        g_queue.push_back(entry);
    }

    void process(u64_t done)
    {
        // destroyed outside the lock: bindless / heap releases take their own
        while (true)
        {
            entry_t e;
            {
                std::scoped_lock lock(g_mutex);
                if (g_queue.empty() || g_queue.front().value > done) { break; }
                e = g_queue.front();
                g_queue.pop_front();
            }
            destroy(e);
        }
    }

    void flush() { process(~0ull); }
} // namespace tau::renderer::deletion
