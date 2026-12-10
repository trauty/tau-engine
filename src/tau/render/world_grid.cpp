#include "world_grid.h"

#include "tau/log.h"
#include "tau/render/light_grid.h"
#include "tau/render/stats.h"
#include "tau/rhi/readback.h"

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

        struct stats_t
        {
            bool valid = false;
            // cells touched by more entries than they list
            u32_t overflow_cells = 0;
            // the most entries touching one cell
            u32_t most_in_cell = 0;
        };

        struct state_t
        {
            readback::persistent_t readback;
            stats_t stats;
            bool reported = false;
        };
        state_t g_grids[GRIDS];

        struct copy_t
        {
            graph::buffer_h counters;
            const readback::persistent_t* readback = nullptr;
        };

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h counters = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, counters), 0, STAT_BYTES, 0);
        }

        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_t& c = *static_cast<const copy_t*>(data);
            readback::record(rc.cmd, *c.readback, graph::buffer(*rc.graph, c.counters));
        }

        // the newest completed copy
        void collect(grid_e grid)
        {
            state_t& s = g_grids[static_cast<u32_t>(grid)];
            const u32_t* w = static_cast<const u32_t*>(readback::take(s.readback));
            if (!w) { return; }
            s.stats = {
                .valid = true,
                .overflow_cells = w[TAU_WORLD_GRID_STAT_OVERFLOW],
                .most_in_cell = w[TAU_WORLD_GRID_STAT_MAX],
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
        for (state_t& s : g_grids) { readback::create(s.readback, STAT_BYTES, "readback: world grid stats"); }
    }

    void shutdown()
    {
        for (state_t& s : g_grids) { s = {}; }
    }

    graph::buffer_h begin_stats(graph::graph_t& g, grid_e grid)
    {
        collect(grid);
        const info_t& info = INFO[static_cast<u32_t>(grid)];
        const graph::buffer_h counters = graph::create_buffer(g, info.copy_pass, {STAT_BYTES});
        const graph::pass_h clear = graph::add_pass(g, info.clear_pass, &record_clear, counters);
        graph::use(g, clear, counters, graph::access_e::TRANSFER_DST);
        return counters;
    }

    void end_stats(graph::graph_t& g, grid_e grid, graph::buffer_h counters)
    {
        const graph::pass_h pass =
            graph::add_pass(g, INFO[static_cast<u32_t>(grid)].copy_pass, &record_copy,
                            copy_t{counters, &g_grids[static_cast<u32_t>(grid)].readback}, graph::PASS_SIDE_EFFECT);
        graph::use(g, pass, counters, graph::access_e::TRANSFER_SRC);
    }

    void skip_stats(grid_e grid) { g_grids[static_cast<u32_t>(grid)].stats = {}; }

    void write_stats(u32_t, stats::sink_t& out)
    {
        for (u32_t i = 0; i < GRIDS; i++)
        {
            const stats_t& s = g_grids[i].stats;
            if (!s.valid) { continue; }
            if (static_cast<grid_e>(i) == grid_e::LIGHTS)
            {
                out.line("{}: most in a cell {}, {} cells over {}, {} slots", INFO[i].name, s.most_in_cell,
                         s.overflow_cells, INFO[i].cap, light_grid::slots());
                continue;
            }
            out.line("{}: most in a cell {}, {} cells over {}", INFO[i].name, s.most_in_cell, s.overflow_cells,
                     INFO[i].cap);
        }
    }
} // namespace tau::renderer::world_grid
