#include "readback.h"

#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace tau::renderer
{
    namespace
    {
        constexpr u64_t MIN_CAPACITY = 64 * 1024;

        struct pending_copy_t
        {
            readback_ticket_t ticket;
            u64_t offset;
            u64_t size;
        };

        struct slot_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            u8_t* mapped = nullptr;
            u64_t capacity = 0;
            u64_t used = 0;
            std::vector<pending_copy_t> pending;
        };

        slot_t slots[MAX_FRAMES_IN_FLIGHT];
        std::unordered_map<readback_ticket_t, std::vector<u8_t>> finished;
        readback_ticket_t next_ticket = 1;

        struct persistent_entry_t
        {
            VkBuffer buffers[MAX_FRAMES_IN_FLIGHT] = {};
            VmaAllocation allocations[MAX_FRAMES_IN_FLIGHT] = {};
            const u8_t* mapped[MAX_FRAMES_IN_FLIGHT] = {};
            // recorded into, not collected yet
            bool marked[MAX_FRAMES_IN_FLIGHT] = {};
            u64_t bytes = 0;
            std::vector<u8_t> latest;
            u32_t latest_slot = 0;
            bool fresh = false;
            bool live = false;
        };
        // id - 1
        std::vector<persistent_entry_t> persistents;
        std::vector<u32_t> free_persistents;

        void release(persistent_entry_t& e)
        {
            for (u32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
            {
                if (e.buffers[i] != VK_NULL_HANDLE)
                {
                    deletion::retire(deletion::buffer(e.buffers[i], e.allocations[i]));
                }
            }
            e = {};
        }

        void destroy(slot_t& slot)
        {
            if (slot.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, slot.buffer, slot.allocation); }
            slot.buffer = VK_NULL_HANDLE;
            slot.allocation = VK_NULL_HANDLE;
            slot.mapped = nullptr;
            slot.capacity = 0;
        }

        // a mapped transfer destination, its mapping; nullptr: no memory (logged)
        u8_t* create_host(u64_t bytes, const char* name, VkBuffer& buffer, VmaAllocation& allocation)
        {
            const VkBufferCreateInfo buf_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = bytes,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };

            VmaAllocationInfo info;
            const VkResult result = vmaCreateBuffer(ctx.allocator, &buf_info, &alloc_info, &buffer, &allocation, &info);
            if (result != VK_SUCCESS)
            {
                TAU_LOG_ERROR("RENDERER", "No {} buffer of {} bytes: {}", name, bytes, result_name(result));
                buffer = VK_NULL_HANDLE;
                allocation = VK_NULL_HANDLE;
                return nullptr;
            }
            device::name_allocation(allocation, name);
            return static_cast<u8_t*>(info.pMappedData);
        }

        bool create(slot_t& slot, u64_t capacity)
        {
            slot.mapped = create_host(capacity, "readback", slot.buffer, slot.allocation);
            slot.capacity = slot.mapped ? capacity : 0;
            return slot.mapped != nullptr;
        }
    } // namespace

    void reserve_readback(u64_t bytes)
    {
        slot_t& slot = slots[ctx.cur_frame];
        if (slot.used != 0 || slot.capacity >= bytes) { return; }
        destroy(slot);
        create(slot, std::max(MIN_CAPACITY, bytes));
    }

    namespace
    {
        // room for size bytes in this frame's buffer, its offset; false: it does not fit
        bool place(slot_t& slot, u64_t size, u64_t& offset)
        {
            offset = (slot.used + 15) & ~u64_t(15);
            if (size == 0) { return false; }
            if (offset + size <= slot.capacity) { return true; }
            // grow before the frame's first copy only
            if (slot.used != 0)
            {
                TAU_LOG_WARN("RENDERER", "Readback of {} bytes does not fit this frame", size);
                return false;
            }
            destroy(slot);
            offset = 0;
            return create(slot, std::max(MIN_CAPACITY, size * 2));
        }

        // semaphore wait alone does not make transfer writes host visible
        void to_host(VkCommandBuffer cmd, VkBuffer buffer, u64_t offset, u64_t size)
        {
            const VkBufferMemoryBarrier2 barrier = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                .buffer = buffer,
                .offset = offset,
                .size = size,
            };
            const VkDependencyInfo dep = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .bufferMemoryBarrierCount = 1,
                .pBufferMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        // the copy's bytes made host visible, its ticket
        readback_ticket_t finish(VkCommandBuffer cmd, slot_t& slot, u64_t offset, u64_t size)
        {
            to_host(cmd, slot.buffer, offset, size);
            const readback_ticket_t ticket = next_ticket++;
            slot.pending.push_back({ticket, offset, size});
            slot.used = offset + size;
            return ticket;
        }
    } // namespace

    readback_ticket_t record_readback(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, u32_t texel_size,
                                      VkRect2D rect)
    {
        slot_t& slot = slots[ctx.cur_frame];
        const u64_t size = u64_t(rect.extent.width) * rect.extent.height * texel_size;
        u64_t offset = 0;
        if (!place(slot, size, offset)) { return READBACK_NONE; }

        const VkBufferImageCopy region = {
            .bufferOffset = offset,
            .imageSubresource = {.aspectMask = aspect, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .imageOffset = {rect.offset.x, rect.offset.y, 0},
            .imageExtent = {rect.extent.width, rect.extent.height, 1},
        };
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot.buffer, 1, &region);
        return finish(cmd, slot, offset, size);
    }

    readback_ticket_t record_readback(VkCommandBuffer cmd, VkBuffer buffer, u64_t offset, u64_t size)
    {
        slot_t& slot = slots[ctx.cur_frame];
        u64_t to = 0;
        if (!place(slot, size, to)) { return READBACK_NONE; }
        const VkBufferCopy region = {.srcOffset = offset, .dstOffset = to, .size = size};
        vkCmdCopyBuffer(cmd, buffer, slot.buffer, 1, &region);
        return finish(cmd, slot, to, size);
    }

    bool fetch_readback(readback_ticket_t ticket, std::vector<u8_t>& out)
    {
        const auto it = finished.find(ticket);
        if (it == finished.end()) { return false; }

        out = std::move(it->second);
        finished.erase(it);
        return true;
    }

    namespace readback
    {
        persistent_t& persistent_t::operator=(persistent_t&& o) noexcept
        {
            if (this != &o)
            {
                reset();
                id = std::exchange(o.id, 0u);
            }
            return *this;
        }

        void persistent_t::reset()
        {
            if (id == 0) { return; }
            // after shutdown: released there
            if (id - 1 < persistents.size())
            {
                release(persistents[id - 1]);
                free_persistents.push_back(id - 1);
            }
            id = 0;
        }

        void create(persistent_t& p, u64_t bytes, const char* name)
        {
            p.reset();
            u32_t index;
            if (!free_persistents.empty())
            {
                index = free_persistents.back();
                free_persistents.pop_back();
            }
            else
            {
                index = static_cast<u32_t>(persistents.size());
                persistents.emplace_back();
            }
            persistent_entry_t& e = persistents[index];
            for (u32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
            {
                e.mapped[i] = create_host(bytes, name, e.buffers[i], e.allocations[i]);
                if (!e.mapped[i])
                {
                    // never read back
                    release(e);
                    free_persistents.push_back(index);
                    return;
                }
            }
            e.bytes = bytes;
            e.latest.assign(bytes, 0);
            e.live = true;
            p.id = index + 1;
        }

        void record(VkCommandBuffer cmd, const persistent_t& p, VkBuffer src, u64_t offset)
        {
            if (!p.valid()) { return; }
            persistent_entry_t& e = persistents[p.id - 1];
            const u32_t slot = ctx.cur_frame;
            const VkBufferCopy region = {.srcOffset = offset, .dstOffset = 0, .size = e.bytes};
            vkCmdCopyBuffer(cmd, src, e.buffers[slot], 1, &region);
            to_host(cmd, e.buffers[slot], 0, e.bytes);
            e.marked[slot] = true;
        }

        const void* take(const persistent_t& p, u32_t* slot)
        {
            if (!p.valid()) { return nullptr; }
            persistent_entry_t& e = persistents[p.id - 1];
            if (!std::exchange(e.fresh, false)) { return nullptr; }
            if (slot) { *slot = e.latest_slot; }
            return e.latest.data();
        }

        void collect(u32_t frame_slot)
        {
            for (persistent_entry_t& e : persistents)
            {
                if (!e.live || !std::exchange(e.marked[frame_slot], false)) { continue; }
                std::memcpy(e.latest.data(), e.mapped[frame_slot], e.bytes);
                e.latest_slot = frame_slot;
                e.fresh = true;
            }

            slot_t& slot = slots[frame_slot];
            for (const pending_copy_t& copy : slot.pending)
            {
                std::vector<u8_t>& bytes = finished[copy.ticket];
                bytes.resize(copy.size);
                std::memcpy(bytes.data(), slot.mapped + copy.offset, copy.size);
            }
            slot.pending.clear();
            slot.used = 0;
        }

        void shutdown()
        {
            for (slot_t& slot : slots)
            {
                destroy(slot);
                slot.pending.clear();
                slot.used = 0;
            }
            finished.clear();
            // owners release theirs at their shutdown, before this
            for (persistent_entry_t& e : persistents)
            {
                if (!e.live) { continue; }
                TAU_LOG_WARN("RENDERER", "A persistent readback outlived the renderer");
                release(e);
            }
            persistents.clear();
            free_persistents.clear();
        }
    } // namespace readback
} // namespace tau::renderer
