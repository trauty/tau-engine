#include "tlas.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"

#include <algorithm>
#include <cstdlib>

namespace tau::renderer::tlas
{
    namespace
    {
        // refits loosen the boxes of far-travelling movers; at this many rays stay as fast as after a build
        constexpr u32_t REFITS_BEFORE_REBUILD = 16;
        constexpr u32_t MIN_CAPACITY = 256;
        constexpr VkBuildAccelerationStructureFlagsKHR BUILD_FLAGS =
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

        VkDeviceSize scratch_alignment()
        {
            static VkDeviceSize alignment = 0;
            if (alignment == 0)
            {
                VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
                    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
                VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                     .pNext = &as_props};
                vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
                alignment = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1);
            }
            return alignment;
        }

        VkAccelerationStructureGeometryKHR geometry(VkDeviceAddress instances)
        {
            return {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                .geometry = {.instances = {.sType =
                                               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                           .arrayOfPointers = VK_FALSE,
                                           .data = {.deviceAddress = instances}}},
            };
        }

        void retire(tlas_t& t)
        {
            if (t.as != VK_NULL_HANDLE)
            {
                deletion::retire(deletion::acceleration_structure(t.as, t.buffer, t.allocation));
            }
            if (t.scratch != VK_NULL_HANDLE) { deletion::retire(deletion::buffer(t.scratch, t.scratch_allocation)); }
            t.as = VK_NULL_HANDLE;
            t.buffer = VK_NULL_HANDLE;
            t.allocation = VK_NULL_HANDLE;
            t.address = 0;
            t.scratch = VK_NULL_HANDLE;
            t.scratch_allocation = VK_NULL_HANDLE;
            t.scratch_address = 0;
            t.capacity = 0;
            t.built = false;
        }

        // sized for `capacity` instances, build and update scratch in one buffer
        void create(tlas_t& t, u32_t capacity)
        {
            const VkAccelerationStructureGeometryKHR geo = geometry(0);
            const VkAccelerationStructureBuildGeometryInfoKHR info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = BUILD_FLAGS,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .geometryCount = 1,
                .pGeometries = &geo,
            };
            VkAccelerationStructureBuildSizesInfoKHR sizes = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                                    &capacity, &sizes);

            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            const VkBufferCreateInfo buffer_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = sizes.accelerationStructureSize,
                .usage =
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            if (vmaCreateBuffer(ctx.allocator, &buffer_info, &alloc, &t.buffer, &t.allocation, nullptr) != VK_SUCCESS)
            {
                TAU_LOG_FATAL("TLAS", "Out of device memory for a {} byte TLAS", sizes.accelerationStructureSize);
                abort();
            }
            device::name_allocation(t.allocation, "tlas");
            device::name(t.buffer, VK_OBJECT_TYPE_BUFFER, "TLAS");
            const VkAccelerationStructureCreateInfoKHR as_info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .buffer = t.buffer,
                .size = sizes.accelerationStructureSize,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
            };
            VK_CHECK(vkCreateAccelerationStructureKHR(ctx.device, &as_info, nullptr, &t.as));
            const VkAccelerationStructureDeviceAddressInfoKHR address_info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                .accelerationStructure = t.as,
            };
            t.address = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &address_info);

            const VkBufferCreateInfo scratch_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = std::max(sizes.buildScratchSize, sizes.updateScratchSize) + scratch_alignment(),
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &scratch_info, &alloc, &t.scratch, &t.scratch_allocation, nullptr));
            device::name(t.scratch, VK_OBJECT_TYPE_BUFFER, "TLAS scratch");
            device::name_allocation(t.scratch_allocation, "tlas scratch");
            t.scratch_address = (get_buffer_address(t.scratch) + scratch_alignment() - 1) & ~(scratch_alignment() - 1);
            t.capacity = capacity;
            t.built = false;
        }

        void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
        {
            const VkMemoryBarrier2 barrier = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = src_stage,
                .srcAccessMask = src_access,
                .dstStageMask = dst_stage,
                .dstAccessMask = dst_access,
            };
            const VkDependencyInfo dependency = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1,
                .pMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(cmd, &dependency);
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const tlas_t& t = **static_cast<tlas_t* const*>(data);
            constexpr VkPipelineStageFlags2 BUILD = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            constexpr VkAccessFlags2 AS_READ = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            constexpr VkAccessFlags2 AS_WRITE = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

            // the instance rows copied this frame, the last frame's queries and build (scratch, the refit source)
            memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | BUILD,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT | AS_READ | AS_WRITE, BUILD,
                           VK_ACCESS_2_SHADER_READ_BIT | AS_READ | AS_WRITE);

            const bool refit = t.update == update_e::REFIT;
            const VkAccelerationStructureGeometryKHR geo = geometry(t.instances);
            const VkAccelerationStructureBuildGeometryInfoKHR info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = BUILD_FLAGS,
                .mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                              : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .srcAccelerationStructure = refit ? t.as : VK_NULL_HANDLE,
                .dstAccelerationStructure = t.as,
                .geometryCount = 1,
                .pGeometries = &geo,
                .scratchData = {.deviceAddress = t.scratch_address},
            };
            const VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = t.count};
            const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
            vkCmdBuildAccelerationStructuresKHR(rc.cmd, 1, &info, &ranges);

            memory_barrier(rc.cmd, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, AS_READ);
        }
    } // namespace

    void build(tlas_t& t, graph::graph_t& g, VkDeviceAddress instances, u32_t count)
    {
        t.update = update_e::SKIP;
        ZoneScopedN("TLAS");

        if (count > t.capacity || t.as == VK_NULL_HANDLE)
        {
            retire(t);
            create(t, std::max(count + count / 2, MIN_CAPACITY));
        }

        // a refit keeps the instance count, order and active set: anything else rebuilds
        if (!t.built || t.structure_changed || count != t.count || t.refits_since_build >= REFITS_BEFORE_REBUILD)
        {
            t.update = update_e::REBUILD;
        }
        else if (t.moved) { t.update = update_e::REFIT; }
        t.structure_changed = false;
        t.moved = false;
        if (t.update == update_e::SKIP) { return; }

        t.instances = instances;
        t.count = count;
        t.built = true;
        if (t.update == update_e::REBUILD)
        {
            t.refits_since_build = 0;
            t.rebuilds++;
        }
        else
        {
            t.refits_since_build++;
            t.refits++;
        }

        tlas_t* const self = &t;
        graph::add_pass(g, t.update == update_e::REBUILD ? "TlasBuild" : "TlasRefit", &record, self,
                        graph::PASS_SIDE_EFFECT);
    }

    void destroy(tlas_t& t) { retire(t); }
} // namespace tau::renderer::tlas
