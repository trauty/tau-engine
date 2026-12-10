#include "transfer.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace tau::renderer::transfer
{
    namespace
    {
        // held from begin() to finish(): the pool and its command buffers are externally synchronised
        std::mutex g_mutex;
        VkCommandPool g_pool = VK_NULL_HANDLE;
        // own staging buffers, freed once the timeline passes
        struct in_flight_t
        {
            VkCommandBuffer cmd;
            u64_t value;
            VkBuffer own_staging = VK_NULL_HANDLE;
            VmaAllocation own_allocation = VK_NULL_HANDLE;
        };
        std::vector<in_flight_t> g_in_flight;
        VkSemaphore g_timeline = VK_NULL_HANDLE;
        // the newest value submitted, under g_mutex
        u64_t g_value = 0;

        // a completed upload the graphics queue has not acquired yet; NONE: one family, only the wait
        enum class acquire_e : u8_t
        {
            NONE,
            IMAGE,
            BUFFER,
        };
        struct acquire_t
        {
            u64_t value = 0;
            acquire_e kind = acquire_e::NONE;
            VkImageMemoryBarrier image = {};
            VkBufferMemoryBarrier buffer = {};
        };
        std::mutex g_acquire_mutex;
        std::vector<acquire_t> g_acquires;

        constexpr VkDeviceSize RING_SIZE = 256ull << 20;
        constexpr VkDeviceSize RING_ALIGN = 16;
        constexpr u64_t PENDING = ~0ull;

        // regions in allocation order, freed from the front once their upload passed
        struct region_t
        {
            VkDeviceSize begin = 0;
            VkDeviceSize end = 0;
            u64_t id = 0;
            // the upload's timeline value, PENDING until submitted, 0 when discarded
            u64_t value = PENDING;
            // for the stall warning
            std::source_location caller;
            std::chrono::steady_clock::time_point staged;
        };

        struct ring_t
        {
            std::mutex mutex;
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            u8_t* data = nullptr;
            std::deque<region_t> regions;
            u64_t next_id = 1;
            // a region was submitted or discarded
            std::condition_variable changed;
        };
        ring_t g_ring;

        // locked
        void reclaim(u64_t done)
        {
            while (!g_ring.regions.empty())
            {
                const region_t& front = g_ring.regions.front();
                if (front.value == PENDING || front.value > done) { break; }
                g_ring.regions.pop_front();
            }
        }

        // locked; the start of a free range of `size`, or RING_SIZE
        VkDeviceSize fit(VkDeviceSize size)
        {
            if (g_ring.regions.empty()) { return 0; }

            const region_t& front = g_ring.regions.front();
            const region_t& back = g_ring.regions.back();
            const VkDeviceSize head = (back.end + RING_ALIGN - 1) & ~(RING_ALIGN - 1);
            const bool wrapped = back.begin < front.begin;

            if (wrapped) { return head + size <= front.begin ? head : RING_SIZE; }
            if (head + size <= RING_SIZE) { return head; }
            return size <= front.begin ? 0 : RING_SIZE;
        }

        region_t* find_region(u64_t id)
        {
            if (g_ring.regions.empty() || id < g_ring.regions.front().id) { return nullptr; }
            const u64_t index = id - g_ring.regions.front().id;
            return index < g_ring.regions.size() ? &g_ring.regions[index] : nullptr;
        }

        void wait_value(u64_t value)
        {
            const VkSemaphoreWaitInfo wait = {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                .semaphoreCount = 1,
                .pSemaphores = &g_timeline,
                .pValues = &value,
            };
            vkWaitSemaphores(ctx.device, &wait, 1'000'000);
        }

        // uploads are serialised from begin() to finish()
        VkCommandBuffer begin()
        {
            const VkCommandBufferAllocateInfo alloc = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = g_pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
            };
            g_mutex.lock();

            // finished uploads give their command buffers back
            const u64_t done = completed();
            for (size_t i = 0; i < g_in_flight.size();)
            {
                if (g_in_flight[i].value > done)
                {
                    i++;
                    continue;
                }
                vkFreeCommandBuffers(ctx.device, g_pool, 1, &g_in_flight[i].cmd);
                if (g_in_flight[i].own_staging != VK_NULL_HANDLE)
                {
                    vmaDestroyBuffer(ctx.allocator, g_in_flight[i].own_staging, g_in_flight[i].own_allocation);
                }
                g_in_flight[i] = g_in_flight.back();
                g_in_flight.pop_back();
            }

            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VK_CHECK(vkAllocateCommandBuffers(ctx.device, &alloc, &cmd));
            const VkCommandBufferBeginInfo begin_info = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            VK_CHECK(vkBeginCommandBuffer(cmd, &begin_info));
            return cmd;
        }

        // the region handed on: its destructor leaves it alone
        void forget(staging_t& staging)
        {
            staging.buffer = VK_NULL_HANDLE;
            staging.own_allocation = VK_NULL_HANDLE;
            staging.data = nullptr;
        }

        // staging freed once copied; graphics acquires from then on
        u64_t finish(VkCommandBuffer cmd, staging_t& staging, const acquire_t& acquire)
        {
            VK_CHECK(vkEndCommandBuffer(cmd));

            // signal values rise in submission order: value and submit under the lock begin() took
            u64_t value = 0;
            {
                std::scoped_lock lock(std::adopt_lock, g_mutex);
                value = ++g_value;
                const VkTimelineSemaphoreSubmitInfo timeline_info = {
                    .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                    .signalSemaphoreValueCount = 1,
                    .pSignalSemaphoreValues = &value,
                };
                const VkSubmitInfo submit_info = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .pNext = &timeline_info,
                    .commandBufferCount = 1,
                    .pCommandBuffers = &cmd,
                    .signalSemaphoreCount = 1,
                    .pSignalSemaphores = &g_timeline,
                };
                VK_CHECK(vkQueueSubmit(ctx.transfer_queue, 1, &submit_info, VK_NULL_HANDLE));
                const bool own = staging.buffer != g_ring.buffer;
                g_in_flight.push_back(
                    {cmd, value, own ? staging.buffer : VK_NULL_HANDLE, own ? staging.own_allocation : VK_NULL_HANDLE});
            }

            if (staging.buffer == g_ring.buffer)
            {
                {
                    std::scoped_lock lock(g_ring.mutex);
                    if (region_t* region = find_region(staging.id)) { region->value = value; }
                }
                g_ring.changed.notify_all();
            }

            acquire_t a = acquire;
            a.value = value;
            {
                std::scoped_lock lock(g_acquire_mutex);
                g_acquires.push_back(a);
            }
            // the region is the upload's now
            forget(staging);
            return value;
        }

        void discard(staging_t& staging)
        {
            if (staging.buffer == VK_NULL_HANDLE) { return; }
            if (staging.buffer != g_ring.buffer)
            {
                vmaDestroyBuffer(ctx.allocator, staging.buffer, staging.own_allocation);
            }
            else
            {
                {
                    std::scoped_lock lock(g_ring.mutex);
                    if (region_t* region = find_region(staging.id)) { region->value = 0; }
                }
                g_ring.changed.notify_all();
            }
            forget(staging);
        }

        // locked; once per stalled stage()
        void warn_stall(VkDeviceSize size, const std::source_location& caller)
        {
            const region_t& front = g_ring.regions.front();
            const f64 age = std::chrono::duration<f64>(std::chrono::steady_clock::now() - front.staged).count();
            TAU_LOG_WARN("TRANSFER",
                         "Staging {} bytes ({}:{}) waits over a second: the oldest region, {} bytes staged {:.1f} s "
                         "ago by {}:{} ({}), is {}",
                         size, caller.file_name(), caller.line(), front.end - front.begin, age,
                         front.caller.file_name(), front.caller.line(), front.caller.function_name(),
                         front.value == PENDING ? "not uploaded or dropped yet" : "still uploading");
        }
    } // namespace

    staging_t::staging_t(staging_t&& other) noexcept
        : buffer(other.buffer), offset(other.offset), data(other.data), size(other.size), id(other.id),
          own_allocation(other.own_allocation)
    { forget(other); }

    staging_t& staging_t::operator=(staging_t&& other) noexcept
    {
        if (this != &other)
        {
            discard(*this);
            buffer = other.buffer;
            offset = other.offset;
            data = other.data;
            size = other.size;
            id = other.id;
            own_allocation = other.own_allocation;
            forget(other);
        }
        return *this;
    }

    staging_t::~staging_t() { discard(*this); }

    void init()
    {
        const VkCommandPoolCreateInfo pool_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = ctx.queue_fam_indices.transfer_family.value(),
        };
        VK_CHECK(vkCreateCommandPool(ctx.device, &pool_info, nullptr, &g_pool));

        const VkSemaphoreTypeCreateInfo type_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        };
        const VkSemaphoreCreateInfo sem_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type_info};
        VK_CHECK(vkCreateSemaphore(ctx.device, &sem_info, nullptr, &g_timeline));
        g_value = 0;

        const VkBufferCreateInfo ring_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = RING_SIZE,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        };
        const VmaAllocationCreateInfo ring_alloc = {
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        };
        VmaAllocationInfo mapped;
        VK_CHECK(vmaCreateBuffer(ctx.allocator, &ring_info, &ring_alloc, &g_ring.buffer, &g_ring.allocation, &mapped));
        device::name_allocation(g_ring.allocation, "staging ring");
        g_ring.data = static_cast<u8_t*>(mapped.pMappedData);
        g_ring.regions.clear();
        device::name(g_ring.buffer, VK_OBJECT_TYPE_BUFFER, "Staging ring");
    }

    void shutdown()
    {
        vmaDestroyBuffer(ctx.allocator, g_ring.buffer, g_ring.allocation);
        g_ring.buffer = VK_NULL_HANDLE;
        g_ring.allocation = VK_NULL_HANDLE;
        g_ring.data = nullptr;
        g_ring.regions.clear();
        // the device is idle
        for (const in_flight_t& f : g_in_flight)
        {
            if (f.own_staging != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, f.own_staging, f.own_allocation); }
        }
        g_in_flight.clear();
        g_acquires.clear();
        vkDestroyCommandPool(ctx.device, g_pool, nullptr);
        vkDestroySemaphore(ctx.device, g_timeline, nullptr);
        g_pool = VK_NULL_HANDLE;
        g_timeline = VK_NULL_HANDLE;
    }

    staging_t stage(VkDeviceSize size, std::source_location caller)
    {
        ZoneScoped;

        // larger than the ring: own buffer
        if (size > RING_SIZE)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            };
            const VmaAllocationCreateInfo alloc = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };
            staging_t own;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VmaAllocationInfo mapped;
            if (vmaCreateBuffer(ctx.allocator, &info, &alloc, &own.buffer, &allocation, &mapped) != VK_SUCCESS)
            {
                return {};
            }
            device::name_allocation(allocation, "staging (large)");
            own.data = static_cast<u8_t*>(mapped.pMappedData);
            own.size = size;
            own.own_allocation = allocation;
            return own;
        }

        const auto start = std::chrono::steady_clock::now();
        bool warned = false;
        for (;;)
        {
            u64_t wait_for = 0;
            {
                std::unique_lock lock(g_ring.mutex);
                reclaim(completed());

                const VkDeviceSize at = fit(size);
                if (at != RING_SIZE)
                {
                    const u64_t id = g_ring.next_id++;
                    g_ring.regions.push_back({at, at + size, id, PENDING, caller, std::chrono::steady_clock::now()});
                    staging_t out;
                    out.buffer = g_ring.buffer;
                    out.offset = at;
                    out.data = g_ring.data + at;
                    out.size = size;
                    out.id = id;
                    return out;
                }

                if (!warned && std::chrono::steady_clock::now() - start > std::chrono::seconds(1))
                {
                    warn_stall(size, caller);
                    warned = true;
                }

                // the oldest region holds the space: its submit, or its upload
                wait_for = g_ring.regions.front().value;
                if (wait_for == PENDING)
                {
                    g_ring.changed.wait_for(lock, std::chrono::milliseconds(1));
                    continue;
                }
            }
            wait_value(wait_for);
        }
    }

    u64_t upload_buffer(staging_t&& staging, VkBuffer buffer, VkDeviceSize size)
    {
        VkCommandBuffer cmd = begin();
        const VkBufferCopy region = {.srcOffset = staging.offset, .dstOffset = 0, .size = size};
        vkCmdCopyBuffer(cmd, staging.buffer, buffer, 1, &region);

        const u32_t transfer_family = ctx.queue_fam_indices.transfer_family.value();
        const u32_t graphics_family = ctx.queue_fam_indices.graphics_family.value();
        const bool same_family = transfer_family == graphics_family;
        const VkAccessFlags reads = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        // one family: a plain barrier; two: the release here, the acquire at the next graphics submit
        VkBufferMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = same_family ? reads : VkAccessFlags(0),
            .srcQueueFamilyIndex = transfer_family,
            .dstQueueFamilyIndex = graphics_family,
            .buffer = buffer,
            .size = size,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             same_family ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                             0, nullptr, 1, &barrier, 0, nullptr);
        acquire_t acquire;
        if (!same_family)
        {
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = reads;
            acquire.kind = acquire_e::BUFFER;
            acquire.buffer = barrier;
        }
        return finish(cmd, staging, acquire);
    }

    u64_t upload_image(staging_t&& staging, VkImage image, const VkImageSubresourceRange& range,
                       const VkBufferImageCopy* regions, u32_t count)
    {
        VkCommandBuffer cmd = begin();
        VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &barrier);
        vkCmdCopyBufferToImage(cmd, staging.buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions);

        const u32_t transfer_family = ctx.queue_fam_indices.transfer_family.value();
        const u32_t graphics_family = ctx.queue_fam_indices.graphics_family.value();
        const bool same_family = transfer_family == graphics_family;

        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = same_family ? VK_ACCESS_SHADER_READ_BIT : VkAccessFlags(0);
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = same_family ? VK_QUEUE_FAMILY_IGNORED : transfer_family;
        barrier.dstQueueFamilyIndex = same_family ? VK_QUEUE_FAMILY_IGNORED : graphics_family;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             same_family
                                 ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                 : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        acquire_t acquire;
        if (!same_family)
        {
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            acquire.kind = acquire_e::IMAGE;
            acquire.image = barrier;
        }
        return finish(cmd, staging, acquire);
    }

    u64_t take_acquires(std::vector<VkImageMemoryBarrier>& images, std::vector<VkBufferMemoryBarrier>& buffers)
    {
        images.clear();
        buffers.clear();
        // nothing reads an upload before completed() passes it: what the recording saw is <= done
        const u64_t done = completed();
        u64_t wait = 0;
        std::scoped_lock lock(g_acquire_mutex);
        size_t kept = 0;
        for (const acquire_t& a : g_acquires)
        {
            if (a.value > done)
            {
                g_acquires[kept++] = a;
                continue;
            }
            wait = std::max(wait, a.value);
            if (a.kind == acquire_e::IMAGE) { images.push_back(a.image); }
            else if (a.kind == acquire_e::BUFFER) { buffers.push_back(a.buffer); }
        }
        g_acquires.resize(kept);
        return wait;
    }

    void wait(u64_t value)
    {
        if (value == 0) { return; }

        const VkSemaphoreWaitInfo wait = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &g_timeline,
            .pValues = &value,
        };
        const VkResult res = vkWaitSemaphores(ctx.device, &wait, UINT64_MAX);
        if (res != VK_SUCCESS)
        {
            TAU_LOG_FATAL("TRANSFER", "Waiting for upload {} failed: {}", value, result_name(res));
            abort();
        }
    }

    VkSemaphore timeline() { return g_timeline; }

    u64_t completed()
    {
        u64_t v = 0;
        vkGetSemaphoreCounterValue(ctx.device, g_timeline, &v);
        return v;
    }
} // namespace tau::renderer::transfer
