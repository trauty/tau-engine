#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/shader_shared.h"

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

    struct stats_t
    {
        bool valid = false;
        // cells touched by more entries than they list
        u32_t overflow_cells = 0;
        // the most entries touching one cell
        u32_t most_in_cell = 0;
    };
    // from the newest completed frame that built it
    TAU_ENGINE_API stats_t stats(grid_e grid);
    TAU_ENGINE_API const char* name(grid_e grid);
    TAU_ENGINE_API u32_t cap(grid_e grid);
} // namespace tau::renderer::world_grid
