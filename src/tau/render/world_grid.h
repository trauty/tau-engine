#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// the camera-centred world grids' shared C++ side (tau_world_grid.slang): their sizes and the stat words each build
// counts its over-cap cells into, read back and logged once per grid
namespace tau::renderer::world_grid
{
    enum class grid_e : u32_t
    {
        LIGHTS,
        DECALS,
        REFL_PROBES,
        COUNT,
    };

    constexpr u64_t bytes(u32_t cell_words)
    {
        return u64_t(TAU_WORLD_GRID_CASCADES) * TAU_WORLD_GRID_DIM * TAU_WORLD_GRID_DIM * TAU_WORLD_GRID_DIM *
               cell_words * 4;
    }

    void init();
    void shutdown();

    // before the grid's build: its stat words this frame, zeroed (the newest completed frame's collected first)
    graph::buffer_h begin_stats(graph::graph_t& g, grid_e grid);
    // after the build: the words read back
    void end_stats(graph::graph_t& g, grid_e grid, graph::buffer_h counters);
    // no build this frame: no stats
    void skip_stats(grid_e grid);

    // every grid's, from the newest completed frame that built it (stats provider)
    void write_stats(u32_t view_hash, stats::sink_t& out);
} // namespace tau::renderer::world_grid
