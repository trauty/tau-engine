#include "frame_upload.h"

#include "tau/log.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace tau::renderer
{
    namespace
    {
        constexpr u64 MIN_BLOCK = 64 * 1024;

        struct block_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            u8* mapped = nullptr;
            VkDeviceAddress address = 0;
            u64 capacity = 0;
            u64 used = 0;
        };

        struct slot_t
        {
            std::vector<block_t> blocks;
            u64 next_capacity = MIN_BLOCK;
        };

        slot_t slots[MAX_FRAMES_IN_FLIGHT];

        // the parameter constants: one buffer behind one descriptor, a part per frame slot
        constexpr u32 PARAMS_PART = 1024 * 1024;
        block_t params;
        u32 params_used[MAX_FRAMES_IN_FLIGHT] = {};
        bool params_full_reported = false;

        void release(block_t& block)
        {
            if (block.buffer != VK_NULL_HANDLE) { device::destroy_buffer(block.buffer, block.allocation); }
            block = {};
        }

        block_t create(u64 capacity, VkBufferUsageFlags usage)
        {
            const VkBufferCreateInfo buf_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = capacity,
                .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            const VmaAllocationCreateInfo alloc_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };

            block_t block;
            VmaAllocationInfo info;
            VK_CHECK(device::create_buffer(buf_info, alloc_info, {device::memory_category::UPLOAD, "frame upload"},
                                           block.buffer, block.allocation, &info));
            block.mapped = static_cast<u8*>(info.pMappedData);
            block.address = get_buffer_address(block.buffer);
            block.capacity = capacity;
            return block;
        }
    } // namespace

    VkDeviceAddress upload_frame_data(const void* data, u64 size) { return upload_frame_buffer(data, size).address; }

    frame_upload_t upload_frame_buffer(const void* data, u64 size)
    {
        if (size == 0) { return {}; }

        slot_t& slot = slots[ctx.cur_frame];

        block_t* block = slot.blocks.empty() ? nullptr : &slot.blocks.back();
        u64 offset = block ? (block->used + 15) & ~u64(15) : 0;

        if (!block || offset + size > block->capacity)
        {
            slot.blocks.push_back(create(std::max(slot.next_capacity, size * 2),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
            block = &slot.blocks.back();
            offset = 0;
        }

        std::memcpy(block->mapped + offset, data, size);
        block->used = offset + size;
        return {block->buffer, offset, block->address + offset};
    }

    u32 upload_params(const void* data, u32 size)
    {
        u32& used = params_used[ctx.cur_frame];
        // the descriptor's whole range stays inside the part
        if (size > MAX_PARAMS || used + MAX_PARAMS > PARAMS_PART)
        {
            if (!std::exchange(params_full_reported, true))
            {
                TAU_LOG_ERROR("VULKAN", "No room for a kernel's {} bytes of parameters ({} in use this frame)", size,
                              used);
            }
            return ~0u;
        }
        const u32 offset = ctx.cur_frame * PARAMS_PART + used;
        std::memcpy(params.mapped + offset, data, size);
        const u32 align = std::max(static_cast<u32>(ctx.properties.limits.minUniformBufferOffsetAlignment), 16u);
        used += (size + align - 1) & ~(align - 1);
        return offset;
    }

    namespace frame_upload
    {
        void init()
        {
            params = create(u64(PARAMS_PART) * MAX_FRAMES_IN_FLIGHT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            const VkDescriptorBufferInfo info = {.buffer = params.buffer, .offset = 0, .range = MAX_PARAMS};
            const VkWriteDescriptorSet write = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = bindless::frame_set(),
                .dstBinding = bindless::PARAMS_BINDING,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                .pBufferInfo = &info,
            };
            vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
        }

        void reset(u32 frame_slot)
        {
            params_used[frame_slot] = 0;
            slot_t& slot = slots[frame_slot];

            // outgrew a block: next frame gets one block of the total
            if (slot.blocks.size() > 1)
            {
                u64 total = 0;
                for (block_t& block : slot.blocks)
                {
                    total += block.capacity;
                    release(block);
                }
                slot.blocks.clear();
                slot.next_capacity = total;
                return;
            }

            for (block_t& block : slot.blocks) { block.used = 0; }
        }

        void shutdown()
        {
            release(params);
            for (slot_t& slot : slots)
            {
                for (block_t& block : slot.blocks) { release(block); }
                slot.blocks.clear();
                slot.next_capacity = MIN_BLOCK;
            }
        }
    } // namespace frame_upload
} // namespace tau::renderer
