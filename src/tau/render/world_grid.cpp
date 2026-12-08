#include "world_grid.h"

#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/renderer_constants.h"

#include <utility>

namespace tau::renderer::world_grid
{
    namespace
    {
        constexpr u64_t STAT_BYTES = TAU_WORLD_GRID_STAT_WORDS * 4;
        constexpr u32_t GRIDS = static_cast<u32_t>(grid_e::COUNT);

        struct info_t
        {
            const char* name;
            u32_t cap;
            // what a full cell leaves out
            const char* dropped;
            const char* view;
            const char* clear_pass;
            const char* copy_pass;
        };
        constexpr info_t INFO[GRIDS] = {
            {"light grid",            TAU_LIGHT_GRID_MAX_PER_CELL,      "the least important are not lit there",   "light grid",
             "LightGridClear",                                                                                                                         "LightGridStats"    },
            {"decal grid",            TAU_DECAL_GRID_MAX_PER_CELL,      "the lowest layers are not drawn there",   "vis decals",
             "DecalGridClear",                                                                                                                         "DecalGridStats"    },
            {"reflection probe grid", TAU_REFL_PROBE_GRID_MAX_PER_CELL, "the largest boxes are not blended there",
             "reflection probes",                                                                                                "ReflProbeGridClear", "ReflProbeGridStats"},
        };

        struct readback_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            const u32_t* mapped = nullptr;
            bool pending = false;
        };

        struct state_t
        {
            readback_t readback[MAX_FRAMES_IN_FLIGHT];
            stats_t stats;
            bool reported = false;
        };
        state_t g_grids[GRIDS];

        struct copy_t
        {
            graph::buffer_h counters;
            VkBuffer dst = VK_NULL_HANDLE;
        };

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h counters = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, counters), 0, STAT_BYTES, 0);
        }

        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_t& c = *static_cast<const copy_t*>(data);
            const VkBufferCopy region = {0, 0, STAT_BYTES};
            vkCmdCopyBuffer(rc.cmd, graph::buffer(*rc.graph, c.counters), c.dst, 1, &region);
        }

        // the completed frame that used this slot last
        void collect(grid_e grid, u32_t slot)
        {
            state_t& s = g_grids[static_cast<u32_t>(grid)];
            readback_t& r = s.readback[slot];
            if (!r.pending) { return; }
            r.pending = false;
            s.stats = {
                .valid = true,
                .overflow_cells = r.mapped[TAU_WORLD_GRID_STAT_OVERFLOW],
                .most_in_cell = r.mapped[TAU_WORLD_GRID_STAT_MAX],
            };
            const info_t& info = INFO[static_cast<u32_t>(grid)];
            if (s.stats.overflow_cells > 0 && !std::exchange(s.reported, true))
            {
                TAU_LOG_WARN("RENDERER",
                             "World grids: the {} has {} cells touched by more than {} (up to {}), {} "
                             "(debug view: {})",
                             info.name, s.stats.overflow_cells, info.cap, s.stats.most_in_cell, info.dropped,
                             info.view);
            }
        }
    } // namespace

    void init()
    {
        for (state_t& s : g_grids)
        {
            for (readback_t& r : s.readback)
            {
                const VkBufferCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .size = STAT_BYTES,
                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                };
                const VmaAllocationCreateInfo alloc = {
                    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                    .usage = VMA_MEMORY_USAGE_AUTO,
                    .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                };
                VmaAllocationInfo out;
                VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &r.buffer, &r.allocation, &out));
                device::name_allocation(r.allocation, "readback: world grid stats");
                r.mapped = static_cast<const u32_t*>(out.pMappedData);
            }
        }
    }

    void shutdown()
    {
        for (state_t& s : g_grids)
        {
            for (readback_t& r : s.readback)
            {
                if (r.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, r.buffer, r.allocation); }
                r = {};
            }
            s.stats = {};
        }
    }

    graph::buffer_h begin_stats(graph::graph_t& g, grid_e grid)
    {
        collect(grid, g.frame_slot);
        const info_t& info = INFO[static_cast<u32_t>(grid)];
        const graph::buffer_h counters = graph::create_buffer(g, info.copy_pass, {STAT_BYTES});
        const graph::pass_h clear = graph::add_pass(g, info.clear_pass, &record_clear, counters);
        graph::use(g, clear, counters, graph::access_e::TRANSFER_DST);
        return counters;
    }

    void end_stats(graph::graph_t& g, grid_e grid, graph::buffer_h counters)
    {
        readback_t& r = g_grids[static_cast<u32_t>(grid)].readback[g.frame_slot];
        r.pending = true;
        const graph::pass_h pass = graph::add_pass(g, INFO[static_cast<u32_t>(grid)].copy_pass, &record_copy,
                                                   copy_t{counters, r.buffer}, graph::PASS_SIDE_EFFECT);
        graph::use(g, pass, counters, graph::access_e::TRANSFER_SRC);
    }

    void skip_stats(grid_e grid) { g_grids[static_cast<u32_t>(grid)].stats = {}; }

    stats_t stats(grid_e grid) { return g_grids[static_cast<u32_t>(grid)].stats; }
    const char* name(grid_e grid) { return INFO[static_cast<u32_t>(grid)].name; }
    u32_t cap(grid_e grid) { return INFO[static_cast<u32_t>(grid)].cap; }
} // namespace tau::renderer::world_grid
