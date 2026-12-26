#include "geometry.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/change_log.h"
#include "tau/render/frame.h"
#include "tau/render/stats.h"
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
        constexpr u32 INITIAL_SLOTS = 1024;
        // BLAS builds per frame, in level-0 triangles (one larger part still goes alone)
        constexpr u64 BUILD_BUDGET_TRIANGLES = 4'000'000;
        // a dynamic BLAS is rebuilt after this many refits: refits drift towards loose boxes
        constexpr u32 REFITS_BEFORE_REBUILD = 64;
        constexpr const char* BLAS_INPUT_PATH = "engine://assets/shaders/blas_input.slang";
        constexpr u32 EXPAND_GROUP_SIZE = 128;
        constexpr const char* BVH_REFIT_PATH = "engine://assets/shaders/bvh_refit.slang";
        constexpr u32 REFIT_GROUP_SIZE = 64;
        // a deformed copy's BVH keeps a float box per node beside its blob (the refit's)
        constexpr u32 REFIT_BOX_BYTES = 32;
        // frames without a static build before the index input shrinks to what refits need
        constexpr u32 INPUT_IDLE_FRAMES = 60;

        enum class blas_state_e : u8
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
            u32 generation = 0;
            u32 triangles = 0;
            blas_state_e state = blas_state_e::NONE;
            // deformed geometry: allow-update, refit in place, never compacted
            bool dynamic = false;
            u32 refits = 0;
            VkDeviceSize build_scratch = 0;
            VkDeviceSize update_scratch = 0;
            part_cull_t cull;
            // software rays: its BVH (address and size above as well), a deformed copy's in its own buffer, made from
            // the source slot's
            bvh::part_ref_t bvh;
            u32 source = NO_SLOT;
            u32 source_generation = 0;
        };

        struct queued_t
        {
            u32 slot = 0;
            u32 generation = 0;
        };

        // per frame slot: the builds whose compacted size its queries hold, read when the slot comes round again
        struct frame_queries_t
        {
            VkQueryPool pool = VK_NULL_HANDLE;
            u32 capacity = 0;
            std::vector<queued_t> built;
        };

        struct state_t
        {
            // the BLAS side; the table has its own lock
            std::mutex mutex;
            table::table_t parts;
            // per slot: its level-0 meshlet spheres (the transparent pass's sort)
            std::vector<std::vector<vec4>> spheres;
            // their normal cones beside them (the particles' order against them)
            std::vector<std::vector<u32>> cones;

            // per part slot; ray-query devices only
            std::vector<blas_t> blas;
            std::vector<queued_t> queue;
            // dynamic slots whose vertices change this frame
            std::vector<queued_t> refit_requests;
            u32 refits_this_frame = 0;
            frame_queries_t queries[MAX_FRAMES_IN_FLIGHT];
            // this frame's index inputs, expanded from the meshlets before the builds; grown when needed
            pipelines::pipeline_h expand_pipeline;
            VkBuffer input = VK_NULL_HANDLE;
            VmaAllocation input_allocation = VK_NULL_HANDLE;
            VkDeviceSize input_size = 0;
            VkDeviceAddress input_address = 0;
            u32 input_idle_frames = 0;
            // per build: its expansion parameters and meshlet count
            std::vector<VkDeviceAddress> expand_params;
            std::vector<u32> expand_groups;
            VkBuffer scratch = VK_NULL_HANDLE;
            VmaAllocation scratch_allocation = VK_NULL_HANDLE;
            VkDeviceSize scratch_size = 0;
            VkDeviceAddress scratch_address = 0;
            VkDeviceSize scratch_alignment = 256;
            u64 built_bytes = 0;
            u64 compacted_bytes = 0;
            // part slots whose ray structure address changed
            change_log::change_log_t log;

            // software rays: the deformed copies' BVH work this frame, read by the pass recording: copies from the
            // source, then the refits (triangles, then a dispatch per depth from the deepest)
            pipelines::pipeline_h refit_triangles;
            pipelines::pipeline_h refit_nodes;
            std::vector<queued_t> bvh_copies;
            VkDeviceAddress bvh_items = 0;
            u32 bvh_item_count = 0;
            u32 bvh_max_triangles = 0;
            std::vector<u32> bvh_level_nodes;
            std::vector<VkDeviceAddress> bvh_level_params;
            u64 bvh_bytes = 0;
            u64 bvh_deformed_bytes = 0;

            // this frame's BLAS work, read by the pass recording
            std::vector<VkAccelerationStructureGeometryKHR> build_geometry;
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> build_info;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> build_range;
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> build_range_ptr;
            std::vector<VkAccelerationStructureKHR> build_handles;
            std::vector<VkCopyAccelerationStructureInfoKHR> compactions;
            u32 build_count = 0;
            u32 query_count = 0;

            // undone by commit when the pass did not run: the builds (back in the queue), refits, the compacted
            // copies (their sources kept, done again with the same size) and the queries
            graph::pass_h pass;
            std::vector<queued_t> staged_builds;
            std::vector<queued_t> staged_refits;
            std::vector<queued_t> staged_queries;
            struct staged_compaction_t
            {
                u32 slot = 0;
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

        void destroy_blas(blas_t& b, u32 slot)
        {
            if (b.as != VK_NULL_HANDLE) { vkDestroyAccelerationStructureKHR(ctx.device, b.as, nullptr); }
            if (b.buffer != VK_NULL_HANDLE) { device::destroy_buffer(b.buffer, b.allocation); }
            // software: counted from add_parts on (a mesh's BVH lives in the mesh's buffer)
            if (!ctx.caps.ray_query) { (b.dynamic ? g.bvh_deformed_bytes : g.bvh_bytes) -= b.size; }
            else if (b.state == blas_state_e::COMPACTED) { g.compacted_bytes -= b.size; }
            else if (b.state == blas_state_e::BUILT) { g.built_bytes -= b.size; }
            b.as = VK_NULL_HANDLE;
            b.buffer = VK_NULL_HANDLE;
            b.allocation = VK_NULL_HANDLE;
            b.address = 0;
            b.size = 0;
            b.bvh = {};
            b.source = NO_SLOT;
            if (b.state != blas_state_e::NONE) { change_log::push(g.log, slot); }
            b.state = blas_state_e::NONE;
        }

        // the part table's hook, after the frames in flight: nothing reads these any more
        void release_blas(u32 first, u32 count)
        {
            std::scoped_lock lock(g.mutex);
            for (u32 slot = first; slot < first + count && slot < g.blas.size(); slot++)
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
            if (device::create_buffer(info, alloc, {device::memory_category::RAY_TRACING, "blas"}, out.buffer,
                                      out.allocation) != VK_SUCCESS)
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

            const u32 n = static_cast<u32>(q.built.size());
            std::vector<VkDeviceSize> sizes(n);
            if (vkGetQueryPoolResults(ctx.device, q.pool, 0, n, n * sizeof(VkDeviceSize), sizes.data(),
                                      sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            {
                for (u32 i = 0; i < n; i++) { compact(q.built[i], sizes[i]); }
            }
            q.built.clear();
        }

        u32 blas_triangles(const gpu::MeshPart& part) { return part.lods[0].triangle_count; }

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
            // data access: a hit hands out its triangle's positions (tau_trace.slang)
            return VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                   VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR |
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
            u64 triangles = 0;
            std::vector<queued_t> taken;
            size_t i = 0;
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
            g.refits_this_frame = static_cast<u32>(refits.size());
            if (taken.empty() && refits.empty()) { return; }

            // static builds first: the queries cover them, in order
            std::stable_partition(taken.begin(), taken.end(),
                                  [](const queued_t& e) { return !g.blas[e.slot].dynamic; });
            const size_t built = taken.size();
            const size_t n = built + refits.size();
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
            for (size_t k = 0; k < n; k++)
            {
                const bool refit = k >= built;
                const u32 slot = refit ? refits[k - built].slot : taken[k].slot;
                gpu::MeshPart part;
                table::read(g.parts, 0, slot, &part);
                blas_t& b = g.blas[slot];
                const u32 primitives = blas_triangles(part);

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
            g.build_count = static_cast<u32>(n);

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
                VK_CHECK(device::create_buffer(info, alloc, {device::memory_category::RAY_TRACING, "blas scratch"},
                                               g.scratch, g.scratch_allocation));
                device::name(g.scratch, VK_OBJECT_TYPE_BUFFER, "BLAS scratch");
                g.scratch_address = get_buffer_address(g.scratch);
            }
            const VkDeviceAddress base = align_up(g.scratch_address, g.scratch_alignment);
            for (size_t k = 0; k < n; k++) { g.build_info[k].scratchData.deviceAddress = base + scratch_offsets[k]; }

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
                VK_CHECK(device::create_buffer(info, alloc, {device::memory_category::RAY_TRACING, "blas index input"},
                                               g.input, g.input_allocation));
                device::name(g.input, VK_OBJECT_TYPE_BUFFER, "BLAS index input");
                g.input_address = get_buffer_address(g.input);
            }
            for (size_t k = 0; k < n; k++)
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
            const size_t queried = taken.size();
            frame_queries_t& q = g.queries[ctx.cur_frame];
            g.query_count = 0;
            if (queried == 0) { return; }
            if (q.capacity < queried)
            {
                if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
                q.capacity = static_cast<u32>(std::max<size_t>(queried, q.capacity * 2));
                const VkQueryPoolCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    .queryCount = q.capacity,
                };
                VK_CHECK(vkCreateQueryPool(ctx.device, &info, nullptr, &q.pool));
            }
            g.staged_queries = std::move(taken);
            g.query_count = static_cast<u32>(queried);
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
            if (g.build_count > 0 && !pipelines::bind(rc, g.expand_pipeline, frame::view_globals_offset(0))) { return; }
            if (g.build_count > 0)
            {
                for (u32 k = 0; k < g.build_count; k++)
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

        // software rays, static parts: the mesh's BVH, traced from now on; dynamic: a buffer of its own for a copy of
        // the source's, copied and refit in the frame
        void add_software(blas_t& b, u32 slot, const parts_desc_t& desc, u32 i)
        {
            if (!desc.dynamic)
            {
                if (i >= desc.bvhs.size() || desc.bvhs[i].address == 0) { return; }
                b.bvh = desc.bvhs[i];
                b.address = b.bvh.address;
                b.size = b.bvh.bytes;
                g.bvh_bytes += b.size;
                b.state = blas_state_e::BUILT;
                change_log::push(g.log, slot);
                return;
            }
            if (desc.source == NO_SLOT || desc.source + i >= g.blas.size()) { return; }
            const blas_t& source = g.blas[desc.source + i];
            if (source.state != blas_state_e::BUILT || source.bvh.address == 0) { return; }

            const VkDeviceSize size = VkDeviceSize(source.bvh.bytes) + VkDeviceSize(source.bvh.nodes) * REFIT_BOX_BYTES;
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            if (device::create_buffer(info, alloc, {device::memory_category::RAY_TRACING, "software BVHs (deformed)"},
                                      b.buffer, b.allocation) != VK_SUCCESS)
            {
                TAU_LOG_ERROR("GEOMETRY", "Out of device memory for a {} byte deformed BVH", size);
                return;
            }
            device::name(b.buffer, VK_OBJECT_TYPE_BUFFER, "Deformed BVH");
            b.bvh = source.bvh;
            b.bvh.buffer = b.buffer;
            b.bvh.offset = 0;
            b.bvh.address = get_buffer_address(b.buffer);
            b.address = b.bvh.address;
            b.size = size;
            g.bvh_deformed_bytes += size;
            b.source = desc.source + i;
            b.source_generation = source.generation;
            b.state = blas_state_e::QUEUED;
            g.queue.push_back({slot, b.generation});
        }

        // the queued copies whose source is still there (else nothing to wait for), this frame's refits of copies
        // made by now; each refit an item, its nodes level by level
        void queue_software()
        {
            g.refits_this_frame = 0;
            g.bvh_copies.clear();
            g.bvh_item_count = 0;
            g.bvh_max_triangles = 0;
            g.bvh_level_nodes.clear();
            g.bvh_level_params.clear();
            for (const queued_t& e : g.queue)
            {
                if (e.slot >= g.blas.size()) { continue; }
                blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || b.state != blas_state_e::QUEUED || !b.dynamic) { continue; }
                const blas_t* source = b.source < g.blas.size() ? &g.blas[b.source] : nullptr;
                if (!source || source->generation != b.source_generation || source->state != blas_state_e::BUILT)
                {
                    b.state = blas_state_e::NONE;
                    continue;
                }
                g.bvh_copies.push_back(e);
            }
            g.queue.clear();

            std::vector<queued_t> refits;
            for (const queued_t& e : g.refit_requests)
            {
                if (e.slot >= g.blas.size()) { continue; }
                const blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || !b.dynamic || b.address == 0) { continue; }
                const bool ready =
                    b.state == blas_state_e::BUILT || std::any_of(g.bvh_copies.begin(), g.bvh_copies.end(),
                                                                  [&](const queued_t& c) { return c.slot == e.slot; });
                if (!ready ||
                    std::any_of(refits.begin(), refits.end(), [&](const queued_t& r) { return r.slot == e.slot; }))
                {
                    continue;
                }
                refits.push_back(e);
            }
            g.refit_requests.clear();
            if (refits.empty()) { return; }

            std::vector<gpu::BvhRefitItem> items(refits.size());
            u32 levels = 0;
            for (size_t k = 0; k < refits.size(); k++)
            {
                const blas_t& b = g.blas[refits[k].slot];
                gpu::MeshPart part;
                table::read(g.parts, 0, refits[k].slot, &part);
                const u32 depth_count = static_cast<u32>(b.bvh.depths.size()) - 1;
                items[k] = {
                    .blob = b.bvh.address,
                    .boxes = b.bvh.address + b.bvh.bytes,
                    .part = upload_frame_data(&part, sizeof(part)),
                    .depths = upload_frame_data(b.bvh.depths.data(), b.bvh.depths.size() * sizeof(u32)),
                    .depth_count = depth_count,
                    .triangles = b.bvh.triangles,
                    .triangle_block = b.bvh.nodes * (bvh::NODE_BYTES / 16),
                };
                g.bvh_max_triangles = std::max(g.bvh_max_triangles, b.bvh.triangles);
                levels = std::max(levels, depth_count);
                if (g.bvh_level_nodes.size() < levels) { g.bvh_level_nodes.resize(levels, 0); }
                for (u32 level = 0; level < depth_count; level++)
                {
                    const u32 d = depth_count - 1 - level;
                    g.bvh_level_nodes[level] =
                        std::max(g.bvh_level_nodes[level], b.bvh.depths[d + 1] - b.bvh.depths[d]);
                }
                g.staged_refits.push_back(refits[k]);
            }
            g.bvh_items = upload_frame_data(items.data(), items.size() * sizeof(gpu::BvhRefitItem));
            g.bvh_item_count = static_cast<u32>(items.size());
            for (u32 level = 0; level < levels; level++)
            {
                const gpu::BvhRefitParams p = {.items = g.bvh_items, .level = level};
                g.bvh_level_params.push_back(upload_frame_data(&p, sizeof(p)));
            }
            g.refits_this_frame = g.bvh_item_count;
        }

        void record_software(const graph::record_ctx_t& rc, const void*)
        {
            constexpr VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            constexpr VkPipelineStageFlags2 COPY = VK_PIPELINE_STAGE_2_COPY_BIT;
            constexpr VkPipelineStageFlags2 COMPUTE = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            constexpr VkAccessFlags2 READ = VK_ACCESS_2_SHADER_READ_BIT;
            constexpr VkAccessFlags2 WRITE = VK_ACCESS_2_SHADER_WRITE_BIT;

            // earlier frames' traversals and refits before this frame's writes
            graph::memory_barrier(rc.cmd, ALL, READ | WRITE, COPY | COMPUTE,
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT | READ | WRITE);
            for (const queued_t& e : g.bvh_copies)
            {
                const blas_t& b = g.blas[e.slot];
                const blas_t& source = g.blas[b.source];
                const VkBufferCopy region = {.srcOffset = source.bvh.offset, .dstOffset = 0, .size = b.bvh.bytes};
                vkCmdCopyBuffer(rc.cmd, source.bvh.buffer, b.buffer, 1, &region);
            }
            if (g.bvh_item_count > 0)
            {
                graph::memory_barrier(rc.cmd, COPY, VK_ACCESS_2_TRANSFER_WRITE_BIT, COMPUTE, READ | WRITE);
                if (!pipelines::bind(rc, g.refit_triangles, frame::view_globals_offset(0)))
                {
                    rc.failed = true;
                    return;
                }
                pipelines::push(rc.cmd, {g.bvh_level_params[0], 0, 0, 0});
                vkCmdDispatch(rc.cmd, (g.bvh_max_triangles + REFIT_GROUP_SIZE - 1) / REFIT_GROUP_SIZE, g.bvh_item_count,
                              1);
                graph::memory_barrier(rc.cmd, COMPUTE, WRITE, COMPUTE, READ | WRITE);
                if (!pipelines::bind(rc, g.refit_nodes, frame::view_globals_offset(0)))
                {
                    rc.failed = true;
                    return;
                }
                for (size_t level = 0; level < g.bvh_level_params.size(); level++)
                {
                    pipelines::push(rc.cmd, {g.bvh_level_params[level], 0, 0, 0});
                    vkCmdDispatch(rc.cmd, (g.bvh_level_nodes[level] + REFIT_GROUP_SIZE - 1) / REFIT_GROUP_SIZE,
                                  g.bvh_item_count, 1);
                    graph::memory_barrier(rc.cmd, COMPUTE, WRITE, COMPUTE, READ | WRITE);
                }
            }
            // the rays read them from here on
            graph::memory_barrier(rc.cmd, COPY | COMPUTE, VK_ACCESS_2_TRANSFER_WRITE_BIT | WRITE, ALL, READ);
        }

        // software rays: the deformed copies' BVH work; without the refit kernels (a broken shader) it waits
        void build_software(graph::graph_t& graph)
        {
            if (!g.refit_triangles.valid()) { g.refit_triangles = pipelines::find(BVH_REFIT_PATH, "refit_triangles"); }
            if (!g.refit_nodes.valid()) { g.refit_nodes = pipelines::find(BVH_REFIT_PATH, "refit_nodes"); }
            g.refits_this_frame = 0;
            if (pipelines::get(g.refit_triangles) == VK_NULL_HANDLE || pipelines::get(g.refit_nodes) == VK_NULL_HANDLE)
            {
                std::sort(g.refit_requests.begin(), g.refit_requests.end(), [](const queued_t& a, const queued_t& b)
                          { return a.slot != b.slot ? a.slot < b.slot : a.generation < b.generation; });
                g.refit_requests.erase(std::unique(g.refit_requests.begin(), g.refit_requests.end(),
                                                   [](const queued_t& a, const queued_t& b)
                                                   { return a.slot == b.slot && a.generation == b.generation; }),
                                       g.refit_requests.end());
                return;
            }
            queue_software();
            g.staged_builds = g.bvh_copies;
            if (!g.bvh_copies.empty() || g.bvh_item_count > 0)
            {
                g.pass = graph::add_pass(graph, "BvhRefit", &record_software, nullptr, 0, graph::PASS_SIDE_EFFECT);
            }
        }

    } // namespace

    void build(graph::graph_t& graph)
    {
        ZoneScopedN("Mesh parts");
        table::build(g.parts, graph);

        std::scoped_lock lock(g.mutex);
        g.compactions.clear();
        g.build_count = 0;
        g.query_count = 0;
        g.pass = {};
        if (!ctx.caps.ray_query)
        {
            build_software(graph);
            return;
        }
        if (!g.expand_pipeline.valid()) { g.expand_pipeline = pipelines::find(BLAS_INPUT_PATH, "expand_meshlets"); }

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
        if (!ctx.caps.ray_query)
        {
            // the copies made are traced from now on; work that did not run is queued again
            const bool ran = g.pass.valid() && !graph::failed(world, g.pass);
            for (const queued_t& e : g.staged_builds)
            {
                blas_t& b = g.blas[e.slot];
                if (b.generation != e.generation || b.state != blas_state_e::QUEUED) { continue; }
                if (!ran)
                {
                    g.queue.push_back(e);
                    continue;
                }
                b.state = blas_state_e::BUILT;
                change_log::push(g.log, e.slot);
            }
            if (!ran)
            {
                g.refit_requests.insert(g.refit_requests.end(), g.staged_refits.begin(), g.staged_refits.end());
            }
            g.staged_builds.clear();
            g.staged_refits.clear();
            g.pass = {};
            return;
        }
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

    graph::pass_h trace_pass()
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
        if (!ctx.caps.ray_query) { return; }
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
        for (u32 slot = 0; slot < g.blas.size(); slot++) { destroy_blas(g.blas[slot], slot); }
        g.blas.clear();
        g.spheres.clear();
        g.cones.clear();
        g.queue.clear();
        for (frame_queries_t& q : g.queries)
        {
            if (q.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, q.pool, nullptr); }
            q = {};
        }
        if (g.scratch != VK_NULL_HANDLE) { device::destroy_buffer(g.scratch, g.scratch_allocation); }
        g.scratch = VK_NULL_HANDLE;
        if (g.input != VK_NULL_HANDLE) { device::destroy_buffer(g.input, g.input_allocation); }
        g.input = VK_NULL_HANDLE;
        g.input_size = 0;
        g.expand_pipeline = {};
        g.refit_triangles = {};
        g.refit_nodes = {};
        g.scratch_size = 0;
        g.built_bytes = 0;
        g.compacted_bytes = 0;
        g.bvh_bytes = 0;
        g.bvh_deformed_bytes = 0;
    }

    u32 add_parts(const parts_desc_t& desc)
    {
        const std::span<const gpu::MeshPart> parts = desc.parts;
        const std::span<const vec4> spheres = desc.spheres;
        if (parts.empty()) { return NO_SLOT; }

        const u32 count = static_cast<u32>(parts.size());
        const u32 first = table::alloc(g.parts, count);
        for (u32 i = 0; i < count; i++) { table::write(g.parts, 0, first + i, &parts[i]); }

        std::scoped_lock lock(g.mutex);
        if (g.blas.size() < first + count) { g.blas.resize(first + count); }
        if (g.spheres.size() < first + count)
        {
            g.spheres.resize(first + count);
            g.cones.resize(first + count);
        }
        size_t sphere = 0;
        for (u32 i = 0; i < count; i++)
        {
            const u32 n = parts[i].lod_count > 0 ? parts[i].lods[0].meshlet_count : 0;
            std::vector<vec4>& own = g.spheres[first + i];
            own.clear();
            if (sphere + n <= spheres.size()) { own.assign(spheres.begin() + sphere, spheres.begin() + sphere + n); }
            std::vector<u32>& cones = g.cones[first + i];
            cones.clear();
            if (sphere + n <= desc.cones.size())
            {
                cones.assign(desc.cones.begin() + sphere, desc.cones.begin() + sphere + n);
            }
            sphere += n;

            blas_t& b = g.blas[first + i];
            b.generation++;
            b.triangles = blas_triangles(parts[i]);
            b.dynamic = desc.dynamic;
            b.refits = 0;
            b.cull = {parts[i].aabb_min, parts[i].aabb_max, 0,
                      parts[i].lod_count > 0 ? parts[i].lods[0].meshlet_count : 0};
            for (u32 l = 0; l < parts[i].lod_count; l++)
            {
                b.cull.meshlets = std::max(b.cull.meshlets, parts[i].lods[l].meshlet_count);
            }
            if (b.triangles == 0) { continue; }
            if (!ctx.caps.ray_query)
            {
                add_software(b, first + i, desc, i);
                continue;
            }
            b.state = blas_state_e::QUEUED;
            g.queue.push_back({first + i, b.generation});
        }
        return first;
    }

    void remove_parts(u32 first, u32 count)
    {
        if (first == NO_SLOT || count == 0) { return; }
        {
            // queued builds and compactions for these slots are dropped from now on
            std::scoped_lock lock(g.mutex);
            for (u32 slot = first; slot < first + count && slot < g.blas.size(); slot++) { g.blas[slot].generation++; }
            for (u32 slot = first; slot < first + count && slot < g.spheres.size(); slot++)
            {
                g.spheres[slot] = {};
                g.cones[slot] = {};
            }
        }
        table::release(g.parts, first, count);
    }

    void refit_parts(u32 first, u32 count)
    {
        if (first == NO_SLOT) { return; }
        std::scoped_lock lock(g.mutex);
        for (u32 slot = first; slot < first + count && slot < g.blas.size(); slot++)
        {
            g.refit_requests.push_back({slot, g.blas[slot].generation});
        }
    }

    u32 refits_this_frame()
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

    parts_lock_t lock_parts() { return {std::unique_lock<std::mutex>(g.mutex)}; }

    VkDeviceAddress parts_lock_t::trace_root(u32 part_slot) const
    {
        if (part_slot >= g.blas.size()) { return 0; }
        const blas_t& b = g.blas[part_slot];
        return b.state == blas_state_e::BUILT || b.state == blas_state_e::COMPACTED ? b.address : 0;
    }

    bool parts_lock_t::traceable(u32 part_slot) const
    { return part_slot >= g.blas.size() || g.blas[part_slot].state != blas_state_e::QUEUED; }

    part_cull_t parts_lock_t::cull(u32 part_slot) const
    { return part_slot < g.blas.size() ? g.blas[part_slot].cull : part_cull_t{}; }

    std::span<const vec4> parts_lock_t::spheres(u32 part_slot) const
    { return part_slot < g.spheres.size() ? std::span<const vec4>(g.spheres[part_slot]) : std::span<const vec4>(); }

    std::span<const u32> parts_lock_t::cones(u32 part_slot) const
    { return part_slot < g.cones.size() ? std::span<const u32>(g.cones[part_slot]) : std::span<const u32>(); }

    u64 trace_changed_since(u64 cursor, std::vector<u32>& out, bool& complete)
    {
        std::scoped_lock lock(g.mutex);
        return change_log::since(g.log, cursor, out, complete);
    }

    u32 trace_queued()
    {
        std::scoped_lock lock(g.mutex);
        u32 queued = 0;
        for (const blas_t& b : g.blas) { queued += b.state == blas_state_e::QUEUED; }
        return queued;
    }

    stats_t stats()
    {
        u32 used = 0;
        u32 capacity = 0;
        u32 growths = 0;
        {
            std::scoped_lock lock(g.parts.mutex);
            used = g.parts.used;
            capacity = g.parts.gpu_slots;
            growths = g.parts.growths;
        }
        std::scoped_lock lock(g.mutex);
        return {
            .meshes = static_cast<u32>(g_meshes.load(std::memory_order_relaxed)),
            .mesh_bytes = static_cast<u64>(g_mesh_bytes.load(std::memory_order_relaxed)),
            .parts = used,
            .part_capacity = capacity,
            .table_bytes = u64(capacity) * sizeof(gpu::MeshPart),
            .table_growths = growths,
            .blas_queued = static_cast<u32>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                          { return b.state == blas_state_e::QUEUED; })),
            .blas_built = static_cast<u32>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                         { return b.state == blas_state_e::BUILT; })),
            .blas_compacted = static_cast<u32>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                             { return b.state == blas_state_e::COMPACTED; })),
            .blas_built_bytes = g.built_bytes,
            .blas_compacted_bytes = g.compacted_bytes,
            .bvh_parts = static_cast<u32>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                        { return !b.dynamic && b.state == blas_state_e::BUILT; })),
            .bvh_bytes = g.bvh_bytes,
            .bvh_deformed = static_cast<u32>(std::count_if(g.blas.begin(), g.blas.end(), [](const blas_t& b)
                                                           { return b.dynamic && b.state == blas_state_e::BUILT; })),
            .bvh_deformed_bytes = g.bvh_deformed_bytes,
        };
    }

    void write_stats(u32, stats::sink_t& out)
    {
        const stats_t s = stats();
        constexpr f64 MB = 1024.0 * 1024.0;
        out.line("geometry: {} meshes in {:.1f} MB; {} parts in a table of {} slots ({:.1f} KB, grown {}x)", s.meshes,
                 static_cast<f64>(s.mesh_bytes) / MB, s.parts, s.part_capacity,
                 static_cast<f64>(s.table_bytes) / 1024.0, s.table_growths);
        if (!ctx.caps.ray_query)
        {
            out.line("BVH: {} parts ({:.1f} MB), {} deformed ({:.1f} MB), {} queued", s.bvh_parts,
                     static_cast<f64>(s.bvh_bytes) / MB, s.bvh_deformed, static_cast<f64>(s.bvh_deformed_bytes) / MB,
                     s.blas_queued);
            return;
        }
        out.line("BLAS: {} queued, {} built ({:.1f} MB), {} compacted ({:.1f} MB)", s.blas_queued, s.blas_built,
                 static_cast<f64>(s.blas_built_bytes) / MB, s.blas_compacted,
                 static_cast<f64>(s.blas_compacted_bytes) / MB);
    }
} // namespace tau::renderer::geometry
