#include "tlas.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace tau::renderer::tlas
{
    namespace
    {
        // refits loosen the boxes of far-travelling movers; at this many rays stay as fast as after a build
        constexpr u32 REFITS_BEFORE_REBUILD = 16;
        constexpr u32 MIN_CAPACITY = 256;
        constexpr VkBuildAccelerationStructureFlagsKHR BUILD_FLAGS =
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        // software: refits rebuild once the tree loosens (bvh::refit_top), at the latest after this many
        constexpr u32 SOFTWARE_REFITS_BEFORE_REBUILD = 1024;
        constexpr VkDeviceSize SOFTWARE_MIN_BYTES = 64 * 1024;

        // the last software top level built, for the stats line
        struct software_stats_t
        {
            u32 instances = 0;
            u32 nodes = 0;
            u64 bytes = 0;
            f64 build_ms = 0.0;
            u64 rebuilds = 0;
            u64 refits = 0;
            bool any = false;
        };
        software_stats_t g_software_stats;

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
        void create(tlas_t& t, u32 capacity)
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
            if (device::create_buffer(buffer_info, alloc, {device::memory_category::RAY_TRACING, "tlas"}, t.buffer,
                                      t.allocation) != VK_SUCCESS)
            {
                TAU_LOG_FATAL("TLAS", "Out of device memory for a {} byte TLAS", sizes.accelerationStructureSize);
                abort();
            }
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
            VK_CHECK(device::create_buffer(scratch_info, alloc, {device::memory_category::RAY_TRACING, "tlas scratch"},
                                           t.scratch, t.scratch_allocation));
            device::name(t.scratch, VK_OBJECT_TYPE_BUFFER, "TLAS scratch");
            t.scratch_address = (get_buffer_address(t.scratch) + scratch_alignment() - 1) & ~(scratch_alignment() - 1);
            t.capacity = capacity;
            t.built = false;
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const tlas_t& t = **static_cast<tlas_t* const*>(data);
            // instances naming BLASes that were never built
            if (t.blas_pass.valid() && graph::failed(*rc.graph, t.blas_pass))
            {
                rc.failed = true;
                return;
            }
            constexpr VkPipelineStageFlags2 BUILD = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            constexpr VkAccessFlags2 AS_READ = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            constexpr VkAccessFlags2 AS_WRITE = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

            // the instance rows copied this frame, the last frame's queries and build (scratch, the refit source)
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | BUILD,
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

            graph::memory_barrier(rc.cmd, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, AS_READ);
        }

        void record_software(const graph::record_ctx_t& rc, const void* data)
        {
            const tlas_t& t = **static_cast<tlas_t* const*>(data);
            constexpr VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            constexpr VkPipelineStageFlags2 COPY = VK_PIPELINE_STAGE_2_COPY_BIT;
            // the last frame's rays before this frame's copy
            graph::memory_barrier(rc.cmd, ALL, VK_ACCESS_2_SHADER_READ_BIT, COPY, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            const VkBufferCopy region = {
                .srcOffset = t.software.upload.offset, .dstOffset = 0, .size = t.software.blob.size()};
            vkCmdCopyBuffer(rc.cmd, t.software.upload.buffer, t.software.buffer, 1, &region);
            graph::memory_barrier(rc.cmd, COPY, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL, VK_ACCESS_2_SHADER_READ_BIT);
        }

        // a refit keeps the instance count, order and active set: anything else rebuilds
        update_e decide(tlas_t& t, u32 count, u32 refits_before_rebuild)
        {
            update_e update = update_e::SKIP;
            if (!t.built || t.structure_changed || count != t.count || t.refits_since_build >= refits_before_rebuild)
            {
                update = update_e::REBUILD;
            }
            else if (t.moved) { update = update_e::REFIT; }
            t.structure_changed = false;
            t.moved = false;
            return update;
        }

        void count_update(tlas_t& t)
        {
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
        }
    } // namespace

    void build(tlas_t& t, graph::graph_t& g, VkDeviceAddress instances, u32 count, graph::pass_h blas_pass)
    {
        t.update = update_e::SKIP;
        t.pass = {};
        if (!ctx.caps.ray_query) { return; }
        ZoneScopedN("TLAS");

        if (count > t.capacity || t.as == VK_NULL_HANDLE)
        {
            retire(t);
            create(t, std::max(count + count / 2, MIN_CAPACITY));
        }

        t.update = decide(t, count, REFITS_BEFORE_REBUILD);
        if (t.update == update_e::SKIP) { return; }

        t.instances = instances;
        t.count = count;
        t.blas_pass = blas_pass;
        t.was_built = t.built;
        t.built = true;
        count_update(t);

        tlas_t* const self = &t;
        t.pass = graph::add_pass(g, t.update == update_e::REBUILD ? "TlasBuild" : "TlasRefit", &record, self,
                                 graph::PASS_SIDE_EFFECT);
    }

    void build_software(tlas_t& t, graph::graph_t& g, std::span<const VkAccelerationStructureInstanceKHR> rows,
                        std::span<const bvh::box_t> boxes)
    {
        t.update = update_e::SKIP;
        t.pass = {};
        const u32 count = static_cast<u32>(rows.size());
        t.update = decide(t, count, SOFTWARE_REFITS_BEFORE_REBUILD);
        if (t.update == update_e::SKIP) { return; }
        ZoneScopedN("TLAS (software)");
        const auto start = std::chrono::steady_clock::now();

        tlas_t::software_t& s = t.software;
        s.instances.clear();
        for (u32 slot = 0; slot < count; slot++)
        {
            const VkAccelerationStructureInstanceKHR& row = rows[slot];
            if (row.accelerationStructureReference == 0 || slot >= boxes.size()) { continue; }
            bvh::instance_t& inst = s.instances.emplace_back();
            for (u32 r = 0; r < 3; r++)
            {
                inst.world[r] = {row.transform.matrix[r][0], row.transform.matrix[r][1], row.transform.matrix[r][2],
                                 row.transform.matrix[r][3]};
            }
            inst.blob = row.accelerationStructureReference;
            inst.slot = row.instanceCustomIndex;
            inst.mask = static_cast<u8>(row.mask);
            inst.flags = static_cast<u8>(row.flags);
            inst.lo = boxes[slot].lo;
            inst.hi = boxes[slot].hi;
        }
        if (t.update != update_e::REFIT || !bvh::refit_top(s.top, s.instances, s.blob))
        {
            t.update = update_e::REBUILD;
            bvh::build_top(s.top, s.instances, s.blob);
        }

        if (s.blob.size() > s.capacity)
        {
            if (s.buffer != VK_NULL_HANDLE) { deletion::retire(deletion::buffer(s.buffer, s.allocation)); }
            const VkDeviceSize capacity = std::max<VkDeviceSize>(s.blob.size() + s.blob.size() / 2, SOFTWARE_MIN_BYTES);
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = capacity,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            if (device::create_buffer(info, alloc, {device::memory_category::RAY_TRACING, "software top level"},
                                      s.buffer, s.allocation) != VK_SUCCESS)
            {
                TAU_LOG_FATAL("TLAS", "Out of device memory for a {} byte software top level", capacity);
                abort();
            }
            device::name(s.buffer, VK_OBJECT_TYPE_BUFFER, "Software top level");
            s.address = get_buffer_address(s.buffer);
            s.capacity = capacity;
        }
        s.upload = upload_frame_buffer(s.blob.data(), s.blob.size());
        s.build_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();

        t.count = count;
        t.blas_pass = {};
        t.was_built = t.built;
        t.built = true;
        count_update(t);
        g_software_stats = {
            .instances = static_cast<u32>(s.instances.size()),
            .nodes = s.top.nodes,
            .bytes = s.blob.size(),
            .build_ms = s.build_ms,
            .rebuilds = t.rebuilds,
            .refits = t.refits,
            .any = true,
        };

        tlas_t* const self = &t;
        t.pass = graph::add_pass(g, t.update == update_e::REBUILD ? "TlasBuild" : "TlasRefit", &record_software, self,
                                 graph::PASS_SIDE_EFFECT);
    }

    void commit(tlas_t& t, const graph::graph_t& world)
    {
        if (t.pass.valid() && graph::failed(world, t.pass))
        {
            t.built = t.was_built;
            t.structure_changed = true;
        }
        t.pass = {};
    }

    void destroy(tlas_t& t)
    {
        retire(t);
        if (t.software.buffer != VK_NULL_HANDLE)
        {
            deletion::retire(deletion::buffer(t.software.buffer, t.software.allocation));
        }
        t.software = {};
    }

    void write_stats(u32, stats::sink_t& out)
    {
        if (ctx.caps.ray_query || !g_software_stats.any) { return; }
        const software_stats_t& s = g_software_stats;
        out.line("top level (software): {} instances, {} nodes, {:.1f} KB, last update {:.2f} ms CPU; {} rebuilds, {} "
                 "refits",
                 s.instances, s.nodes, static_cast<f64>(s.bytes) / 1024.0, s.build_ms, s.rebuilds, s.refits);
    }
} // namespace tau::renderer::tlas
