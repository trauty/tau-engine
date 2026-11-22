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
#include <limits>
#include <mutex>
#include <vector>

namespace tau::renderer::geometry
{
    namespace
    {
        constexpr u32_t INITIAL_SLOTS = 1024;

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

        void release_slots(u32_t first, u32_t count)
        {
            std::scoped_lock lock(g.mutex);
            free_range(first, count);
            g.used -= count;
        }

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
        frame::register_producer("MeshPartTable"_h, std::numeric_limits<i32>::min(), &build);
    }

    void shutdown()
    {
        std::scoped_lock lock(g.mutex);
        if (g.table != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g.table, g.allocation); }
        g.table = VK_NULL_HANDLE;
        g.allocation = VK_NULL_HANDLE;
        g.table_slots = 0;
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
        }
        g.used += count;
        return first;
    }

    void remove_parts(u32_t first, u32_t count)
    {
        if (first == NO_SLOT || count == 0) { return; }
        deletion::retire(deletion::callback(&release_slots, first, count));
    }

    void track_mesh(i64 bytes, i32 meshes)
    {
        g_mesh_bytes.fetch_add(bytes, std::memory_order_relaxed);
        g_meshes.fetch_add(meshes, std::memory_order_relaxed);
    }

    graph::buffer_h parts(const graph::graph_t&) { return g.handle; }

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
        };
    }

    void log_stats()
    {
        const stats_t s = stats();
        TAU_LOG_INFO("GEOMETRY", "{} meshes in {:.1f} MB; {} parts in a table of {} slots ({:.1f} KB, grown {}x)",
                     s.meshes, static_cast<f64>(s.mesh_bytes) / 1048576.0, s.parts, s.part_capacity,
                     static_cast<f64>(s.table_bytes) / 1024.0, s.table_growths);
    }
} // namespace tau::renderer::geometry
