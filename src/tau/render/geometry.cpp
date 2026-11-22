#include "geometry.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

namespace tau::renderer::geometry
{
    namespace
    {
        constexpr u32_t INITIAL_SLOTS = 1024;
        // BLAS builds per frame, in level-0 triangles (one larger part still goes alone)
        constexpr u64_t BUILD_BUDGET_TRIANGLES = 4'000'000;

        enum class blas_state_e : u8_t
        {
            NONE,
            QUEUED,
            BUILT,
            COMPACTED,
        };

        struct blas_t
        {
            VkAccelerationStructureKHR as = VK_NULL_HANDLE;
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            VkDeviceSize size = 0;
            // bumped when the slot is removed or reused: queued work for another generation is dropped
            u32_t generation = 0;
            u32_t triangles = 0;
            blas_state_e state = blas_state_e::NONE;
        };

        struct queued_t
        {
            u32_t slot = 0;
            u32_t generation = 0;
        };

        // per frame slot: the builds whose compacted size its queries hold, read when the slot comes round again
        struct frame_queries_t
        {
            VkQueryPool pool = VK_NULL_HANDLE;
            u32_t capacity = 0;
            std::vector<queued_t> built;
        };

        struct range_t
        {
            u32_t first = 0;
            u32_t count = 0;
        };

        struct copy_t
        {
            VkBuffer src = VK_NULL_HANDLE;
            VkBufferCopy region{};
        };

        struct state_t
        {
            std::mutex mutex;

            // CPU mirror, one record per slot; capacity grows freely, the GPU table follows at a frame
            std::vector<gpu::MeshPart> records;
            // sorted by first, neighbours merged
            std::vector<range_t> free;
            // slots written since the last frame
            std::vector<u32_t> dirty;
            u32_t used = 0;

            VkBuffer table = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            u32_t table_slots = 0;
            u32_t growths = 0;

            // per slot, beside records; ray-query devices only
            std::vector<blas_t> blas;
            std::vector<queued_t> queue;
            frame_queries_t queries[MAX_FRAMES_IN_FLIGHT];
            VkBuffer scratch = VK_NULL_HANDLE;
            VmaAllocation scratch_allocation = VK_NULL_HANDLE;
            VkDeviceSize scratch_size = 0;
            VkDeviceAddress scratch_address = 0;
            VkDeviceSize scratch_alignment = 256;
            u64_t built_bytes = 0;
            u64_t compacted_bytes = 0;

            // this frame's BLAS work, read by the pass recording
            std::vector<VkAccelerationStructureGeometryKHR> build_geometry;
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> build_info;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> build_range;
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> build_range_ptr;
            std::vector<VkAccelerationStructureKHR> build_handles;
            std::vector<VkCopyAccelerationStructureInfoKHR> compactions;
            u32_t query_count = 0;

            // this frame's work, read by the pass recording; a growth's copy comes first
            std::vector<copy_t> copies;
            bool grew = false;
            graph::buffer_h handle;
        };

        state_t g;
        std::atomic<i64> g_mesh_bytes = 0;
        std::atomic<i32> g_meshes = 0;

        // locked
        u32_t alloc_range(u32_t count)
        {
            for (std::size_t i = 0; i < g.free.size(); i++)
            {
                range_t& r = g.free[i];
                if (r.count < count) { continue; }
                const u32_t first = r.first;
                r.first += count;
                r.count -= count;
                if (r.count == 0) { g.free.erase(g.free.begin() + static_cast<std::ptrdiff_t>(i)); }
                return first;
            }

            // none fits: the CPU mirror grows at its end, merging a free tail
            u32_t first = static_cast<u32_t>(g.records.size());
            if (!g.free.empty() && g.free.back().first + g.free.back().count == first)
            {
                first = g.free.back().first;
                g.free.pop_back();
            }
            g.records.resize(first + count);
            g.blas.resize(first + count);
            return first;
        }

        // locked
        void free_range(u32_t first, u32_t count)
        {
            const auto at = std::lower_bound(g.free.begin(), g.free.end(), first,
                                             [](const range_t& r, u32_t f) { return r.first < f; });
            const auto it = g.free.insert(at, {first, count});
            const std::size_t i = static_cast<std::size_t>(it - g.free.begin());
            if (i + 1 < g.free.size() && g.free[i].first + g.free[i].count == g.free[i + 1].first)
            {
                g.free[i].count += g.free[i + 1].count;
                g.free.erase(g.free.begin() + static_cast<std::ptrdiff_t>(i) + 1);
            }
            if (i > 0 && g.free[i - 1].first + g.free[i - 1].count == g.free[i].first)
            {
                g.free[i - 1].count += g.free[i].count;
                g.free.erase(g.free.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }

        void destroy_blas(blas_t& b)
        {
            if (b.as != VK_NULL_HANDLE) { vkDestroyAccelerationStructureKHR(ctx.device, b.as, nullptr); }
            if (b.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, b.buffer, b.allocation); }
            if (b.state == blas_state_e::COMPACTED) { g.compacted_bytes -= b.size; }
            else if (b.state == blas_state_e::BUILT) { g.built_bytes -= b.size; }
            b.as = VK_NULL_HANDLE;
            b.buffer = VK_NULL_HANDLE;
            b.allocation = VK_NULL_HANDLE;
            b.address = 0;
            b.size = 0;
            b.state = blas_state_e::NONE;
        }

        // after the frames in flight: nothing reads them any more
        void release_slots(u32_t first, u32_t count)
        {
            std::scoped_lock lock(g.mutex);
            for (u32_t slot = first; slot < first + count && slot < g.blas.size(); slot++)
            {
                destroy_blas(g.blas[slot]);
            }
            free_range(first, count);
            g.used -= count;
        }

        // an acceleration structure in its own buffer
        bool create_as(VkDeviceSize size, blas_t& out)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage =
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            if (vmaCreateBuffer(ctx.allocator, &info, &alloc, &out.buffer, &out.allocation, nullptr) != VK_SUCCESS)
            {
                return false;
            }
            const VkAccelerationStructureCreateInfoKHR as_info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .buffer = out.buffer,
                .size = size,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            };
            VK_CHECK(vkCreateAccelerationStructureKHR(ctx.device, &as_info, nullptr, &out.as));
            const VkAccelerationStructureDeviceAddressInfoKHR address_info = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                .accelerationStructure = out.as,
            };
            out.address = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &address_info);
            out.size = size;
            return true;
        }

        void retire_blas(const blas_t& b)
        { deletion::retire(deletion::acceleration_structure(b.as, b.buffer, b.allocation)); }

        VkBuffer create_table(u32_t slots, VmaAllocation& allocation)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = VkDeviceSize(slots) * sizeof(gpu::MeshPart),
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            VkBuffer buffer = VK_NULL_HANDLE;
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &buffer, &allocation, nullptr));
            device::name(buffer, VK_OBJECT_TYPE_BUFFER, "Mesh parts");
            return buffer;
        }

        VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) / a * a; }

        // the last builds of this frame slot: its fence has passed, so their compacted sizes are there
        void collect_compactions()
        {
            frame_queries_t& q = g.queries[ctx.cur_frame];
            if (q.built.empty()) { return; }

            const u32_t n = static_cast<u32_t>(q.built.size());
            std::vector<VkDeviceSize> sizes(n);
            if (vkGetQueryPoolResults(ctx.device, q.pool, 0, n, n * sizeof(VkDeviceSize), sizes.data(),
                                      sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            {
                return;
            }

            for (u32_t i = 0; i < n; i++)
            {
                const queued_t e = q.built[i];
                if (e.slot >= g.blas.size()) { continue; }
                blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || b.state != blas_state_e::BUILT) { continue; }

                blas_t compact;
                compact.generation = b.generation;
                compact.triangles = b.triangles;
                if (sizes[i] == 0 || sizes[i] >= b.size || !create_as(sizes[i], compact))
                {
                    // nothing to gain: the built one stays
                    g.built_bytes -= b.size;
                    g.compacted_bytes += b.size;
                    b.state = blas_state_e::COMPACTED;
                    continue;
                }
                g.compactions.push_back({
                    .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
                    .src = b.as,
                    .dst = compact.as,
                    .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
                });
                // read by this frame's copy, gone after it
                retire_blas(b);
                g.built_bytes -= b.size;
                g.compacted_bytes += compact.size;
                compact.state = blas_state_e::COMPACTED;
                b = compact;
            }
            q.built.clear();
        }

        // queued parts up to the budget, built in one call, their compacted sizes into this slot's queries
        void queue_builds()
        {
            u64_t triangles = 0;
            std::vector<queued_t> taken;
            std::size_t i = 0;
            for (; i < g.queue.size(); i++)
            {
                const queued_t e = g.queue[i];
                if (e.slot >= g.blas.size()) { continue; }
                const blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || b.state != blas_state_e::QUEUED) { continue; }
                if (!taken.empty() && triangles + b.triangles > BUILD_BUDGET_TRIANGLES) { break; }
                taken.push_back(e);
                triangles += b.triangles;
            }
            g.queue.erase(g.queue.begin(), g.queue.begin() + static_cast<std::ptrdiff_t>(i));
            if (taken.empty()) { return; }

            const std::size_t n = taken.size();
            g.build_geometry.resize(n);
            g.build_info.resize(n);
            g.build_range.resize(n);
            g.build_range_ptr.resize(n);
            g.build_handles.resize(n);
            std::vector<VkDeviceSize> scratch_offsets(n);
            VkDeviceSize scratch_total = 0;

            for (std::size_t k = 0; k < n; k++)
            {
                const gpu::MeshPart& part = g.records[taken[k].slot];
                blas_t& b = g.blas[taken[k].slot];
                const u32_t primitives = part.lods[0].index_count / 3;

                g.build_geometry[k] = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                    .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                    .geometry = {.triangles =
                                     {
                                         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                         .vertexData = {.deviceAddress = part.positions},
                                         .vertexStride = 12,
                                         .maxVertex = part.vertex_count > 0 ? part.vertex_count - 1 : 0,
                                         .indexType = VK_INDEX_TYPE_UINT32,
                                         .indexData = {.deviceAddress = part.indices +
                                                                        VkDeviceAddress(part.lods[0].first_index) * 4},
                                     }},
                    // masked materials need alpha(): Part 4
                    .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
                };
                g.build_info[k] = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                    .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                             VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
                    .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                    .geometryCount = 1,
                    .pGeometries = &g.build_geometry[k],
                };

                VkAccelerationStructureBuildSizesInfoKHR sizes = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                        &g.build_info[k], &primitives, &sizes);
                if (!create_as(sizes.accelerationStructureSize, b))
                {
                    TAU_LOG_FATAL("GEOMETRY", "Out of device memory for a {} byte BLAS",
                                  sizes.accelerationStructureSize);
                    abort();
                }
                g.build_info[k].dstAccelerationStructure = b.as;
                b.state = blas_state_e::BUILT;
                g.built_bytes += b.size;

                scratch_offsets[k] = align_up(scratch_total, g.scratch_alignment);
                scratch_total = scratch_offsets[k] + sizes.buildScratchSize;
                g.build_range[k] = {.primitiveCount = primitives};
                g.build_range_ptr[k] = &g.build_range[k];
                g.build_handles[k] = b.as;
            }

            // one scratch for the batch, grown when needed
            if (scratch_total + g.scratch_alignment > g.scratch_size)
            {
                if (g.scratch != VK_NULL_HANDLE)
                {
                    deletion::retire(deletion::buffer(g.scratch, g.scratch_allocation));
                }
                g.scratch_size = std::max(scratch_total + g.scratch_alignment, g.scratch_size + g.scratch_size / 2);
                const VkBufferCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = g.scratch_size,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                };
                const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
                VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &g.scratch, &g.scratch_allocation, nullptr));
                device::name(g.scratch, VK_OBJECT_TYPE_BUFFER, "BLAS scratch");
                g.scratch_address = get_buffer_address(g.scratch);
            }
            const VkDeviceAddress base = align_up(g.scratch_address, g.scratch_alignment);
            for (std::size_t k = 0; k < n; k++)
            {
                g.build_info[k].scratchData.deviceAddress = base + scratch_offsets[k];
            }

            // this slot's last use has completed (its fence): the pool can be replaced at once
            frame_queries_t& q = g.queries[ctx.cur_frame];
            if (q.capacity < n)
            {
                if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
                q.capacity = static_cast<u32_t>(std::max<std::size_t>(n, q.capacity * 2));
                const VkQueryPoolCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    .queryCount = q.capacity,
                };
                VK_CHECK(vkCreateQueryPool(ctx.device, &info, nullptr, &q.pool));
            }
            q.built = std::move(taken);
            g.query_count = static_cast<u32_t>(n);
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

        void record_blas(const graph::record_ctx_t& rc, const void*)
        {
            constexpr VkPipelineStageFlags2 BUILD = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            constexpr VkAccessFlags2 AS_READ = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            constexpr VkAccessFlags2 AS_WRITE = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

            // earlier frames' builds (the compaction sources, the scratch) before this frame's
            memory_barrier(rc.cmd, BUILD, AS_WRITE, BUILD, AS_READ | AS_WRITE);
            for (const VkCopyAccelerationStructureInfoKHR& c : g.compactions)
            {
                vkCmdCopyAccelerationStructureKHR(rc.cmd, &c);
            }
            if (g.query_count > 0)
            {
                const frame_queries_t& q = g.queries[ctx.cur_frame];
                vkCmdResetQueryPool(rc.cmd, q.pool, 0, g.query_count);
                vkCmdBuildAccelerationStructuresKHR(rc.cmd, g.query_count, g.build_info.data(),
                                                    g.build_range_ptr.data());
                memory_barrier(rc.cmd, BUILD, AS_WRITE, BUILD, AS_READ);
                vkCmdWriteAccelerationStructuresPropertiesKHR(rc.cmd, g.query_count, g.build_handles.data(),
                                                              VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                              q.pool, 0);
            }
            // the TLAS build and ray queries read them from here on
            memory_barrier(rc.cmd, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, AS_READ);
        }

        void record(const graph::record_ctx_t& rc, const void*)
        {
            for (std::size_t i = 0; i < g.copies.size(); i++)
            {
                vkCmdCopyBuffer(rc.cmd, g.copies[i].src, g.table, 1, &g.copies[i].region);
                // changed records overwrite what the growth copied
                if (i == 0 && g.grew && g.copies.size() > 1)
                {
                    const VkMemoryBarrier2 barrier = {
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    };
                    const VkDependencyInfo dependency = {
                        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        .memoryBarrierCount = 1,
                        .pMemoryBarriers = &barrier,
                    };
                    vkCmdPipelineBarrier2(rc.cmd, &dependency);
                }
            }
        }

        // the frame's first producer: grows the table, copies what changed since the last frame
        void build(graph::graph_t& graph, const frame::targets_t&, ecs::registry_t&)
        {
            ZoneScopedN("Mesh part table");
            std::scoped_lock lock(g.mutex);
            g.copies.clear();
            g.grew = false;
            VkBuffer old_table = VK_NULL_HANDLE;
            VkDeviceSize old_size = 0;

            const u32_t needed = static_cast<u32_t>(g.records.size());
            if (needed > g.table_slots)
            {
                // a bigger table, the old rows copied on this queue, the old buffer gone after the frames in flight
                const u32_t slots = std::max(needed, g.table_slots + g.table_slots / 2);
                VmaAllocation allocation = VK_NULL_HANDLE;
                const VkBuffer table = create_table(slots, allocation);
                if (g.table != VK_NULL_HANDLE)
                {
                    old_table = g.table;
                    old_size = VkDeviceSize(g.table_slots) * sizeof(gpu::MeshPart);
                    g.copies.push_back({
                        g.table, {0, 0, old_size}
                    });
                    deletion::retire(deletion::buffer(g.table, g.allocation));
                    g.grew = true;
                }
                TAU_LOG_INFO("GEOMETRY", "Mesh part table grew from {} to {} slots", g.table_slots, slots);
                g.table = table;
                g.allocation = allocation;
                g.address = get_buffer_address(table);
                g.table_slots = slots;
                g.growths++;
            }

            // dirty slots in runs, each run one copy from this frame's upload memory
            std::sort(g.dirty.begin(), g.dirty.end());
            g.dirty.erase(std::unique(g.dirty.begin(), g.dirty.end()), g.dirty.end());
            for (std::size_t i = 0; i < g.dirty.size();)
            {
                std::size_t end = i + 1;
                while (end < g.dirty.size() && g.dirty[end] == g.dirty[end - 1] + 1) { end++; }
                const u32_t first = g.dirty[i];
                const u32_t count = static_cast<u32_t>(end - i);
                const frame_upload_t src =
                    upload_frame_buffer(&g.records[first], VkDeviceSize(count) * sizeof(gpu::MeshPart));
                g.copies.push_back({
                    src.buffer,
                    {src.offset, VkDeviceSize(first) * sizeof(gpu::MeshPart),
                             VkDeviceSize(count) * sizeof(gpu::MeshPart)}
                });
                i = end;
            }
            g.dirty.clear();

            g.compactions.clear();
            g.query_count = 0;
            if (ctx.caps.ray_query)
            {
                collect_compactions();
                queue_builds();
                if (!g.compactions.empty() || g.query_count > 0)
                {
                    graph::add_pass(graph, "BlasBuild", &record_blas, nullptr, 0, graph::PASS_SIDE_EFFECT);
                }
            }

            g.handle = graph::import_buffer(graph, "MeshParts", g.table,
                                            VkDeviceSize(g.table_slots) * sizeof(gpu::MeshPart), g.address);
            if (!g.copies.empty())
            {
                const graph::pass_h pass =
                    graph::add_pass(graph, "MeshPartUpload", &record, nullptr, 0, graph::PASS_SIDE_EFFECT);
                graph::use(graph, pass, g.handle, graph::access_e::TRANSFER_DST);
                if (old_table != VK_NULL_HANDLE)
                {
                    graph::use(graph, pass, graph::import_buffer(graph, "MeshPartsOld", old_table, old_size),
                               graph::access_e::TRANSFER_SRC);
                }
            }
        }
    } // namespace

    void init()
    {
        std::scoped_lock lock(g.mutex);
        g.table = create_table(INITIAL_SLOTS, g.allocation);
        g.address = get_buffer_address(g.table);
        g.table_slots = INITIAL_SLOTS;
        if (ctx.caps.ray_query)
        {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                 .pNext = &as_props};
            vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
            g.scratch_alignment = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1);
        }
        frame::register_producer("MeshPartTable"_h, std::numeric_limits<i32>::min(), &build);
    }

    void shutdown()
    {
        std::scoped_lock lock(g.mutex);
        if (g.table != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g.table, g.allocation); }
        g.table = VK_NULL_HANDLE;
        g.allocation = VK_NULL_HANDLE;
        g.table_slots = 0;
        for (blas_t& b : g.blas) { destroy_blas(b); }
        g.blas.clear();
        g.queue.clear();
        for (frame_queries_t& q : g.queries)
        {
            if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
            q = {};
        }
        if (g.scratch != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g.scratch, g.scratch_allocation); }
        g.scratch = VK_NULL_HANDLE;
        g.scratch_size = 0;
        g.built_bytes = 0;
        g.compacted_bytes = 0;
        g.records.clear();
        g.free.clear();
        g.dirty.clear();
        g.copies.clear();
        g.used = 0;
    }

    u32_t add_parts(std::span<const gpu::MeshPart> parts)
    {
        if (parts.empty()) { return NO_SLOT; }

        std::scoped_lock lock(g.mutex);
        const u32_t count = static_cast<u32_t>(parts.size());
        const u32_t first = alloc_range(count);
        for (u32_t i = 0; i < count; i++)
        {
            g.records[first + i] = parts[i];
            g.dirty.push_back(first + i);

            blas_t& b = g.blas[first + i];
            b.generation++;
            b.triangles = parts[i].lods[0].index_count / 3;
            if (ctx.caps.ray_query && b.triangles > 0)
            {
                b.state = blas_state_e::QUEUED;
                g.queue.push_back({first + i, b.generation});
            }
        }
        g.used += count;
        return first;
    }

    void remove_parts(u32_t first, u32_t count)
    {
        if (first == NO_SLOT || count == 0) { return; }
        {
            // queued builds and compactions for these slots are dropped from now on
            std::scoped_lock lock(g.mutex);
            for (u32_t slot = first; slot < first + count && slot < g.blas.size(); slot++)
            {
                g.blas[slot].generation++;
            }
        }
        deletion::retire(deletion::callback(&release_slots, first, count));
    }

    void track_mesh(i64 bytes, i32 meshes)
    {
        g_mesh_bytes.fetch_add(bytes, std::memory_order_relaxed);
        g_meshes.fetch_add(meshes, std::memory_order_relaxed);
    }

    graph::buffer_h parts(const graph::graph_t&) { return g.handle; }

    u32_t blas_queued()
    {
        std::scoped_lock lock(g.mutex);
        u32_t queued = 0;
        for (const blas_t& b : g.blas) { queued += b.state == blas_state_e::QUEUED; }
        return queued;
    }

    stats_t stats()
    {
        std::scoped_lock lock(g.mutex);
        return {
            .meshes = static_cast<u32_t>(g_meshes.load(std::memory_order_relaxed)),
            .mesh_bytes = static_cast<u64_t>(g_mesh_bytes.load(std::memory_order_relaxed)),
            .parts = g.used,
            .part_capacity = g.table_slots,
            .table_bytes = u64_t(g.table_slots) * sizeof(gpu::MeshPart),
            .table_growths = g.growths,
            .blas_queued = static_cast<u32_t>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                            { return b.state == blas_state_e::QUEUED; })),
            .blas_built = static_cast<u32_t>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                           { return b.state == blas_state_e::BUILT; })),
            .blas_compacted = static_cast<u32_t>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                               { return b.state == blas_state_e::COMPACTED; })),
            .blas_built_bytes = g.built_bytes,
            .blas_compacted_bytes = g.compacted_bytes,
        };
    }

    void log_stats()
    {
        const stats_t s = stats();
        TAU_LOG_INFO("GEOMETRY", "{} meshes in {:.1f} MB; {} parts in a table of {} slots ({:.1f} KB, grown {}x)",
                     s.meshes, static_cast<f64>(s.mesh_bytes) / 1048576.0, s.parts, s.part_capacity,
                     static_cast<f64>(s.table_bytes) / 1024.0, s.table_growths);
        if (ctx.caps.ray_query)
        {
            TAU_LOG_INFO("GEOMETRY", "BLAS: {} queued, {} built ({:.1f} MB), {} compacted ({:.1f} MB)", s.blas_queued,
                         s.blas_built, static_cast<f64>(s.blas_built_bytes) / 1048576.0, s.blas_compacted,
                         static_cast<f64>(s.blas_compacted_bytes) / 1048576.0);
        }
    }
} // namespace tau::renderer::geometry
