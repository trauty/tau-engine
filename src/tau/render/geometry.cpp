#include "geometry.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/change_log.h"
#include "tau/render/frame.h"
#include "tau/render/table.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace tau::renderer::geometry
{
    namespace
    {
        constexpr u32_t INITIAL_SLOTS = 1024;
        // BLAS builds per frame, in level-0 triangles (one larger part still goes alone)
        constexpr u64_t BUILD_BUDGET_TRIANGLES = 4'000'000;
        // a dynamic BLAS is rebuilt after this many refits: refits drift towards loose boxes
        constexpr u32_t REFITS_BEFORE_REBUILD = 64;
        constexpr const char* BLAS_INPUT_PATH = "engine://assets/shaders/blas_input.slang";
        constexpr u32_t EXPAND_GROUP_SIZE = 128;
        // frames without a static build before the index input shrinks to what refits need
        constexpr u32_t INPUT_IDLE_FRAMES = 60;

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
            // deformed geometry: allow-update, refit in place, never compacted
            bool dynamic = false;
            u32_t refits = 0;
            VkDeviceSize build_scratch = 0;
            VkDeviceSize update_scratch = 0;
            part_cull_t cull;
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

        struct state_t
        {
            // the BLAS side; the table has its own lock
            std::mutex mutex;
            table::table_t parts;
            // per slot: its level-0 meshlet spheres (the transparent pass's sort)
            std::vector<std::vector<vec4>> spheres;

            // per part slot; ray-query devices only
            std::vector<blas_t> blas;
            std::vector<queued_t> queue;
            // dynamic slots whose vertices change this frame
            std::vector<queued_t> refit_requests;
            u32_t refits_this_frame = 0;
            frame_queries_t queries[MAX_FRAMES_IN_FLIGHT];
            // this frame's index inputs, expanded from the meshlets before the builds; grown when needed
            pipelines::pipeline_h expand_pipeline;
            VkBuffer input = VK_NULL_HANDLE;
            VmaAllocation input_allocation = VK_NULL_HANDLE;
            VkDeviceSize input_size = 0;
            VkDeviceAddress input_address = 0;
            u32_t input_idle_frames = 0;
            // per build: its expansion parameters and meshlet count
            std::vector<VkDeviceAddress> expand_params;
            std::vector<u32_t> expand_groups;
            VkBuffer scratch = VK_NULL_HANDLE;
            VmaAllocation scratch_allocation = VK_NULL_HANDLE;
            VkDeviceSize scratch_size = 0;
            VkDeviceAddress scratch_address = 0;
            VkDeviceSize scratch_alignment = 256;
            u64_t built_bytes = 0;
            u64_t compacted_bytes = 0;
            // part slots whose BLAS address changed
            change_log::change_log_t log;

            // this frame's BLAS work, read by the pass recording
            std::vector<VkAccelerationStructureGeometryKHR> build_geometry;
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> build_info;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> build_range;
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> build_range_ptr;
            std::vector<VkAccelerationStructureKHR> build_handles;
            std::vector<VkCopyAccelerationStructureInfoKHR> compactions;
            u32_t build_count = 0;
            u32_t query_count = 0;

            // undone by commit when the pass did not run: the builds (back in the queue), refits, the compacted
            // copies (their sources kept, done again with the same size) and the queries
            graph::pass_h pass;
            std::vector<queued_t> staged_builds;
            std::vector<queued_t> staged_refits;
            std::vector<queued_t> staged_queries;
            struct staged_compaction_t
            {
                u32_t slot = 0;
                blas_t source;
                VkDeviceSize size = 0;
            };
            std::vector<staged_compaction_t> staged_compactions;
            struct retry_t
            {
                queued_t e;
                VkDeviceSize size = 0;
            };
            std::vector<retry_t> retry_compactions;
        };

        state_t g;
        std::atomic<i64> g_mesh_bytes = 0;
        std::atomic<i32> g_meshes = 0;

        void destroy_blas(blas_t& b, u32_t slot)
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
            if (b.state != blas_state_e::NONE) { change_log::push(g.log, slot); }
            b.state = blas_state_e::NONE;
        }

        // the part table's hook, after the frames in flight: nothing reads these any more
        void release_blas(u32_t first, u32_t count)
        {
            std::scoped_lock lock(g.mutex);
            for (u32_t slot = first; slot < first + count && slot < g.blas.size(); slot++)
            {
                destroy_blas(g.blas[slot], slot);
            }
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
            device::name_allocation(out.allocation, "blas");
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

        VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) / a * a; }

        void compact(queued_t e, VkDeviceSize size)
        {
            if (e.slot >= g.blas.size()) { return; }
            blas_t& b = g.blas[e.slot];
            if (b.generation != e.generation || b.state != blas_state_e::BUILT) { return; }

            blas_t compact;
            compact.generation = b.generation;
            compact.triangles = b.triangles;
            compact.cull = b.cull;
            if (size == 0 || size >= b.size || !create_as(size, compact))
            {
                // nothing to gain: the built one stays
                g.built_bytes -= b.size;
                g.compacted_bytes += b.size;
                b.state = blas_state_e::COMPACTED;
                return;
            }
            g.compactions.push_back({
                .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
                .src = b.as,
                .dst = compact.as,
                .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
            });
            // read by this frame's copy: retired once it ran
            g.staged_compactions.push_back({e.slot, b, size});
            g.built_bytes -= b.size;
            g.compacted_bytes += compact.size;
            compact.state = blas_state_e::COMPACTED;
            b = compact;
            change_log::push(g.log, e.slot);
        }

        // the last builds of this frame slot (its fence has passed, so their compacted sizes are there), and the
        // compactions a failed frame did not copy
        void collect_compactions()
        {
            for (const auto& [e, size] : g.retry_compactions) { compact(e, size); }
            g.retry_compactions.clear();

            frame_queries_t& q = g.queries[ctx.cur_frame];
            if (q.built.empty()) { return; }

            const u32_t n = static_cast<u32_t>(q.built.size());
            std::vector<VkDeviceSize> sizes(n);
            if (vkGetQueryPoolResults(ctx.device, q.pool, 0, n, n * sizeof(VkDeviceSize), sizes.data(),
                                      sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            {
                for (u32_t i = 0; i < n; i++) { compact(q.built[i], sizes[i]); }
            }
            q.built.clear();
        }

        u32_t blas_triangles(const gpu::MeshPart& part) { return part.lods[0].triangle_count; }

        // positions as they are, indices expanded from level 0's meshlets
        VkAccelerationStructureGeometryKHR triangles_of(const gpu::MeshPart& part, VkDeviceAddress indices)
        {
            return {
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
                                     .indexData = {.deviceAddress = indices},
                                 }},
                // masked instances are FORCE_NO_OPAQUE in the TLAS
                .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
        }

        VkBuildAccelerationStructureFlagsKHR build_flags(bool dynamic)
        {
            return VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                   (dynamic ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
                            : VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);
        }

        // queued parts up to the budget and this frame's refits, built in one call; the static ones' compacted
        // sizes into this slot's queries. Without the expansion pipeline (a broken shader) everything waits
        void queue_builds(bool can_build)
        {
            g.refits_this_frame = 0;
            if (!can_build)
            {
                std::sort(g.refit_requests.begin(), g.refit_requests.end(), [](const queued_t& a, const queued_t& b)
                          { return a.slot != b.slot ? a.slot < b.slot : a.generation < b.generation; });
                g.refit_requests.erase(std::unique(g.refit_requests.begin(), g.refit_requests.end(),
                                                   [](const queued_t& a, const queued_t& b)
                                                   { return a.slot == b.slot && a.generation == b.generation; }),
                                       g.refit_requests.end());
                return;
            }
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

            // built ones only (a queued one builds from this frame's vertices anyway), each slot once
            std::vector<queued_t> refits;
            for (const queued_t& e : g.refit_requests)
            {
                if (e.slot >= g.blas.size()) { continue; }
                blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || !b.dynamic || b.state != blas_state_e::BUILT) { continue; }
                if (std::any_of(refits.begin(), refits.end(), [&](const queued_t& r) { return r.slot == e.slot; }))
                {
                    continue;
                }
                refits.push_back(e);
            }
            g.refit_requests.clear();
            g.refits_this_frame = static_cast<u32_t>(refits.size());
            if (taken.empty() && refits.empty()) { return; }

            // static builds first: the queries cover them, in order
            std::stable_partition(taken.begin(), taken.end(),
                                  [](const queued_t& e) { return !g.blas[e.slot].dynamic; });
            const std::size_t built = taken.size();
            const std::size_t n = built + refits.size();
            g.expand_params.resize(n);
            g.expand_groups.resize(n);
            std::vector<VkDeviceSize> input_offsets(n);
            VkDeviceSize input_total = 0;
            g.build_geometry.resize(n);
            g.build_info.resize(n);
            g.build_range.resize(n);
            g.build_range_ptr.resize(n);
            g.build_handles.resize(n);
            std::vector<VkDeviceSize> scratch_offsets(n);
            VkDeviceSize scratch_total = 0;

            g.build_handles.clear();
            for (std::size_t k = 0; k < n; k++)
            {
                const bool refit = k >= built;
                const u32_t slot = refit ? refits[k - built].slot : taken[k].slot;
                gpu::MeshPart part;
                table::read(g.parts, 0, slot, &part);
                blas_t& b = g.blas[slot];
                const u32_t primitives = blas_triangles(part);

                // refits too: the update reads the build input again
                input_offsets[k] = input_total;
                input_total += VkDeviceSize(primitives) * 12;
                g.expand_groups[k] = (primitives + EXPAND_GROUP_SIZE - 1) / EXPAND_GROUP_SIZE;
                g.expand_params[k] = upload_frame_data(&part, sizeof(part));

                // a refit past its count rebuilds in place: same geometry, same size
                const bool update = refit && b.refits < REFITS_BEFORE_REBUILD;
                g.build_geometry[k] = triangles_of(part, 0);
                g.build_info[k] = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                    .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    .flags = build_flags(b.dynamic),
                    .mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                   : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                    .srcAccelerationStructure = update ? b.as : VK_NULL_HANDLE,
                    .geometryCount = 1,
                    .pGeometries = &g.build_geometry[k],
                };

                VkDeviceSize scratch = 0;
                if (refit)
                {
                    g.staged_refits.push_back(refits[k - built]);
                    b.refits = update ? b.refits + 1 : 0;
                    scratch = update ? b.update_scratch : b.build_scratch;
                }
                else
                {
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
                    b.state = blas_state_e::BUILT;
                    g.staged_builds.push_back(taken[k]);
                    b.refits = 0;
                    b.build_scratch = sizes.buildScratchSize;
                    b.update_scratch = sizes.updateScratchSize;
                    g.built_bytes += b.size;
                    change_log::push(g.log, slot);
                    if (!b.dynamic) { g.build_handles.push_back(b.as); }
                    scratch = sizes.buildScratchSize;
                }
                g.build_info[k].dstAccelerationStructure = b.as;

                scratch_offsets[k] = align_up(scratch_total, g.scratch_alignment);
                scratch_total = scratch_offsets[k] + scratch;
                g.build_range[k] = {.primitiveCount = primitives};
                g.build_range_ptr[k] = &g.build_range[k];
            }
            g.build_count = static_cast<u32_t>(n);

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
                device::name_allocation(g.scratch_allocation, "blas scratch");
                g.scratch_address = get_buffer_address(g.scratch);
            }
            const VkDeviceAddress base = align_up(g.scratch_address, g.scratch_alignment);
            for (std::size_t k = 0; k < n; k++)
            {
                g.build_info[k].scratchData.deviceAddress = base + scratch_offsets[k];
            }

            // the index inputs, grown like the scratch; a load's size is given back once only refits are left
            g.input_idle_frames = built > 0 ? 0 : g.input_idle_frames + 1;
            const bool shrink = g.input_idle_frames > INPUT_IDLE_FRAMES && g.input_size > input_total * 2;
            if (input_total > g.input_size || shrink)
            {
                if (g.input != VK_NULL_HANDLE) { deletion::retire(deletion::buffer(g.input, g.input_allocation)); }
                g.input_size = shrink ? input_total : std::max(input_total, g.input_size + g.input_size / 2);
                const VkBufferCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = g.input_size,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                             VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                };
                const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
                VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &g.input, &g.input_allocation, nullptr));
                device::name(g.input, VK_OBJECT_TYPE_BUFFER, "BLAS index input");
                device::name_allocation(g.input_allocation, "blas index input");
                g.input_address = get_buffer_address(g.input);
            }
            for (std::size_t k = 0; k < n; k++)
            {
                const VkDeviceAddress indices = g.input_address + input_offsets[k];
                g.build_geometry[k].geometry.triangles.indexData.deviceAddress = indices;
                const gpu::BlasInputParams params = {g.expand_params[k], indices};
                g.expand_params[k] = upload_frame_data(&params, sizeof(params));
            }

            // the static builds' compacted sizes; this slot's last use has completed (its fence): the pool can be
            // replaced at once
            taken.erase(
                std::remove_if(taken.begin(), taken.end(), [](const queued_t& e) { return g.blas[e.slot].dynamic; }),
                taken.end());
            const std::size_t queried = taken.size();
            frame_queries_t& q = g.queries[ctx.cur_frame];
            g.query_count = 0;
            if (queried == 0) { return; }
            if (q.capacity < queried)
            {
                if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
                q.capacity = static_cast<u32_t>(std::max<std::size_t>(queried, q.capacity * 2));
                const VkQueryPoolCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    .queryCount = q.capacity,
                };
                VK_CHECK(vkCreateQueryPool(ctx.device, &info, nullptr, &q.pool));
            }
            g.staged_queries = std::move(taken);
            g.query_count = static_cast<u32_t>(queried);
        }

        void record_blas(const graph::record_ctx_t& rc, const void*)
        {
            constexpr VkPipelineStageFlags2 BUILD = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            constexpr VkAccessFlags2 AS_READ = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            constexpr VkAccessFlags2 AS_WRITE = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

            // earlier frames' builds (the compaction sources, the scratch, the index input) before this frame's
            graph::memory_barrier(rc.cmd, BUILD, AS_WRITE | VK_ACCESS_2_SHADER_READ_BIT,
                                  BUILD | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                  AS_READ | AS_WRITE | VK_ACCESS_2_SHADER_WRITE_BIT);
            // nothing recorded: commit undoes the frame's BLAS work
            if (g.build_count > 0 && !pipelines::bind(rc, g.expand_pipeline, frame::first_view_globals_offset()))
            {
                return;
            }
            if (g.build_count > 0)
            {
                for (u32_t k = 0; k < g.build_count; k++)
                {
                    pipelines::push(rc.cmd, {g.expand_params[k], 0, 0, 0});
                    vkCmdDispatch(rc.cmd, g.expand_groups[k], 1, 1);
                }
                graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                      BUILD, VK_ACCESS_2_SHADER_READ_BIT);
            }
            for (const VkCopyAccelerationStructureInfoKHR& c : g.compactions)
            {
                vkCmdCopyAccelerationStructureKHR(rc.cmd, &c);
            }
            if (g.build_count > 0)
            {
                vkCmdBuildAccelerationStructuresKHR(rc.cmd, g.build_count, g.build_info.data(),
                                                    g.build_range_ptr.data());
            }
            if (g.query_count > 0)
            {
                const frame_queries_t& q = g.queries[ctx.cur_frame];
                vkCmdResetQueryPool(rc.cmd, q.pool, 0, g.query_count);
                graph::memory_barrier(rc.cmd, BUILD, AS_WRITE, BUILD, AS_READ);
                vkCmdWriteAccelerationStructuresPropertiesKHR(rc.cmd, g.query_count, g.build_handles.data(),
                                                              VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                              q.pool, 0);
            }
            // the TLAS build and ray queries read them from here on
            graph::memory_barrier(rc.cmd, BUILD, AS_WRITE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, AS_READ);
        }

    } // namespace

    void build(graph::graph_t& graph)
    {
        ZoneScopedN("Mesh parts");
        table::build(g.parts, graph);

        std::scoped_lock lock(g.mutex);
        if (!g.expand_pipeline.valid()) { g.expand_pipeline = pipelines::find(BLAS_INPUT_PATH, "expand_meshlets"); }
        g.compactions.clear();
        g.build_count = 0;
        g.query_count = 0;
        g.pass = {};

        collect_compactions();
        // pipelines change only between frames: a build that cannot expand its indices is not taken
        queue_builds(pipelines::get(g.expand_pipeline) != VK_NULL_HANDLE);
        // no builds or refits at all for a while: the index input goes
        if (g.build_count == 0 && ++g.input_idle_frames > INPUT_IDLE_FRAMES && g.input != VK_NULL_HANDLE)
        {
            deletion::retire(deletion::buffer(g.input, g.input_allocation));
            g.input = VK_NULL_HANDLE;
            g.input_size = 0;
        }
        if (!g.compactions.empty() || g.build_count > 0)
        {
            g.pass = graph::add_pass(graph, "BlasBuild", &record_blas, nullptr, 0, graph::PASS_SIDE_EFFECT);
        }
    }

    void commit(const graph::graph_t& world)
    {
        table::commit(g.parts, world);
        std::scoped_lock lock(g.mutex);
        if (!g.pass.valid() || !graph::failed(world, g.pass))
        {
            for (const auto& c : g.staged_compactions) { retire_blas(c.source); }
            if (!g.staged_queries.empty()) { g.queries[ctx.cur_frame].built = std::move(g.staged_queries); }
        }
        else
        {
            // the compacted copies were never written: the sources again, compacted next frame
            for (const auto& c : g.staged_compactions)
            {
                blas_t& b = g.blas[c.slot];
                retire_blas(b);
                g.compacted_bytes -= b.size;
                g.built_bytes += c.source.size;
                b = c.source;
                change_log::push(g.log, c.slot);
                g.retry_compactions.push_back({
                    {c.slot, b.generation},
                    c.size
                });
            }
            // never built: queued again, first
            for (const queued_t& e : g.staged_builds)
            {
                blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || b.state != blas_state_e::BUILT) { continue; }
                retire_blas(b);
                g.built_bytes -= b.size;
                b.as = VK_NULL_HANDLE;
                b.buffer = VK_NULL_HANDLE;
                b.allocation = VK_NULL_HANDLE;
                b.address = 0;
                b.size = 0;
                b.state = blas_state_e::QUEUED;
                change_log::push(g.log, e.slot);
            }
            g.queue.insert(g.queue.begin(), g.staged_builds.begin(), g.staged_builds.end());
            g.refit_requests.insert(g.refit_requests.end(), g.staged_refits.begin(), g.staged_refits.end());
        }
        g.staged_compactions.clear();
        g.staged_builds.clear();
        g.staged_refits.clear();
        g.staged_queries.clear();
        g.pass = {};
    }

    void import(graph::graph_t& view) { table::import(g.parts, view); }

    graph::pass_h blas_pass()
    {
        std::scoped_lock lock(g.mutex);
        return g.pass;
    }

    void init()
    {
        table::create(g.parts, "Mesh parts",
                      {
                          {"MeshParts", sizeof(gpu::MeshPart)}
        },
                      INITIAL_SLOTS);
        g.parts.on_free = &release_blas;
        std::scoped_lock lock(g.mutex);
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                             .pNext = &as_props};
        vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
        g.scratch_alignment = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1);
    }

    void shutdown()
    {
        table::destroy(g.parts);
        std::scoped_lock lock(g.mutex);
        for (u32_t slot = 0; slot < g.blas.size(); slot++) { destroy_blas(g.blas[slot], slot); }
        g.blas.clear();
        g.spheres.clear();
        g.queue.clear();
        for (frame_queries_t& q : g.queries)
        {
            if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
            q = {};
        }
        if (g.scratch != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g.scratch, g.scratch_allocation); }
        g.scratch = VK_NULL_HANDLE;
        if (g.input != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g.input, g.input_allocation); }
        g.input = VK_NULL_HANDLE;
        g.input_size = 0;
        g.expand_pipeline = {};
        g.scratch_size = 0;
        g.built_bytes = 0;
        g.compacted_bytes = 0;
    }

    u32_t add_parts(std::span<const gpu::MeshPart> parts, bool dynamic, std::span<const vec4> spheres)
    {
        if (parts.empty()) { return NO_SLOT; }

        const u32_t count = static_cast<u32_t>(parts.size());
        const u32_t first = table::alloc(g.parts, count);
        for (u32_t i = 0; i < count; i++) { table::write(g.parts, 0, first + i, &parts[i]); }

        std::scoped_lock lock(g.mutex);
        if (g.blas.size() < first + count) { g.blas.resize(first + count); }
        if (g.spheres.size() < first + count) { g.spheres.resize(first + count); }
        std::size_t sphere = 0;
        for (u32_t i = 0; i < count; i++)
        {
            const u32_t n = parts[i].lod_count > 0 ? parts[i].lods[0].meshlet_count : 0;
            std::vector<vec4>& own = g.spheres[first + i];
            own.clear();
            if (sphere + n <= spheres.size()) { own.assign(spheres.begin() + sphere, spheres.begin() + sphere + n); }
            sphere += n;

            blas_t& b = g.blas[first + i];
            b.generation++;
            b.triangles = blas_triangles(parts[i]);
            b.dynamic = dynamic;
            b.refits = 0;
            b.cull = {parts[i].aabb_min, parts[i].aabb_max, 0,
                      parts[i].lod_count > 0 ? parts[i].lods[0].meshlet_count : 0};
            for (u32_t l = 0; l < parts[i].lod_count; l++)
            {
                b.cull.meshlets = std::max(b.cull.meshlets, parts[i].lods[l].meshlet_count);
            }
            if (b.triangles > 0)
            {
                b.state = blas_state_e::QUEUED;
                g.queue.push_back({first + i, b.generation});
            }
        }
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
            for (u32_t slot = first; slot < first + count && slot < g.spheres.size(); slot++) { g.spheres[slot] = {}; }
        }
        table::release(g.parts, first, count);
    }

    void refit_parts(u32_t first, u32_t count)
    {
        if (first == NO_SLOT) { return; }
        std::scoped_lock lock(g.mutex);
        for (u32_t slot = first; slot < first + count && slot < g.blas.size(); slot++)
        {
            g.refit_requests.push_back({slot, g.blas[slot].generation});
        }
    }

    u32_t refits_this_frame()
    {
        std::scoped_lock lock(g.mutex);
        return g.refits_this_frame;
    }

    void track_mesh(i64 bytes, i32 meshes)
    {
        g_mesh_bytes.fetch_add(bytes, std::memory_order_relaxed);
        g_meshes.fetch_add(meshes, std::memory_order_relaxed);
    }

    graph::buffer_h parts(const graph::graph_t&) { return table::buffer(g.parts, 0); }

    VkDeviceAddress parts_address() { return table::address(g.parts, 0); }

    std::unique_lock<std::mutex> lock_blas() { return std::unique_lock<std::mutex>(g.mutex); }

    VkDeviceAddress blas_address_locked(u32_t part_slot)
    {
        if (part_slot >= g.blas.size()) { return 0; }
        const blas_t& b = g.blas[part_slot];
        return b.state == blas_state_e::BUILT || b.state == blas_state_e::COMPACTED ? b.address : 0;
    }

    part_cull_t part_cull(u32_t part_slot)
    {
        std::scoped_lock lock(g.mutex);
        return part_cull_locked(part_slot);
    }

    part_cull_t part_cull_locked(u32_t part_slot)
    { return part_slot < g.blas.size() ? g.blas[part_slot].cull : part_cull_t{}; }

    void part_meshlet_spheres(u32_t part_slot, std::vector<vec4>& out)
    {
        std::scoped_lock lock(g.mutex);
        if (part_slot < g.spheres.size()) { out = g.spheres[part_slot]; }
        else
        {
            out.clear();
        }
    }

    u64_t blas_changed_since(u64_t cursor, std::vector<u32_t>& out, bool& complete)
    {
        std::scoped_lock lock(g.mutex);
        return change_log::since(g.log, cursor, out, complete);
    }

    u32_t blas_queued()
    {
        std::scoped_lock lock(g.mutex);
        u32_t queued = 0;
        for (const blas_t& b : g.blas) { queued += b.state == blas_state_e::QUEUED; }
        return queued;
    }

    stats_t stats()
    {
        u32_t used = 0;
        u32_t capacity = 0;
        u32_t growths = 0;
        {
            std::scoped_lock lock(g.parts.mutex);
            used = g.parts.used;
            capacity = g.parts.gpu_slots;
            growths = g.parts.growths;
        }
        std::scoped_lock lock(g.mutex);
        return {
            .meshes = static_cast<u32_t>(g_meshes.load(std::memory_order_relaxed)),
            .mesh_bytes = static_cast<u64_t>(g_mesh_bytes.load(std::memory_order_relaxed)),
            .parts = used,
            .part_capacity = capacity,
            .table_bytes = u64_t(capacity) * sizeof(gpu::MeshPart),
            .table_growths = growths,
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
        TAU_LOG_INFO("GEOMETRY", "BLAS: {} queued, {} built ({:.1f} MB), {} compacted ({:.1f} MB)", s.blas_queued,
                     s.blas_built, static_cast<f64>(s.blas_built_bytes) / 1048576.0, s.blas_compacted,
                     static_cast<f64>(s.blas_compacted_bytes) / 1048576.0);
    }
} // namespace tau::renderer::geometry
