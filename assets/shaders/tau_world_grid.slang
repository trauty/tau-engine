// camera centred cascaded world grids (shader_shared.h "world grids"): the cascades, a cell's lookup and its u16 list;
// the decal grid and the light grid differ only in cell size and words per cell
module tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const uint DIM = TAU_WORLD_GRID_DIM;
static const uint GROUP = TAU_WORLD_GRID_GROUP;

// cascade c's corner (xyz) and cell size (w) around the centre
public float4 world_grid_cascade(uint c, float3 center, float base_cell)
{
    const float cell = base_cell * float(1u << c);
    return float4(floor(center / cell) * cell - cell * float(DIM / 2u), cell);
}

// the first word of the cell holding pos in the finest cascade that holds it, ~0 outside every cascade
public uint world_grid_cell(float3 pos, float3 center, float base_cell, uint cell_words)
{
    for (uint c = 0u; c < TAU_WORLD_GRID_CASCADES; c++)
    {
        const float4 casc = world_grid_cascade(c, center, base_cell);
        const float3 g = (pos - casc.xyz) / casc.w;
        if (all(g >= 0.0f) && all(g < float(DIM)))
        {
            const uint3 i = min(uint3(g), DIM - 1u);
            return (((c * DIM + i.z) * DIM + i.y) * DIM + i.x) * cell_words;
        }
    }
    return ~0u;
}

// the header word: count (bits 0-7), extra (8-15), the first id (16-31)
public uint world_grid_count(uint* grid, uint cell) { return cell == ~0u ? 0u : grid[cell] & 0xFFu; }
public uint world_grid_extra(uint* grid, uint cell) { return cell == ~0u ? 0u : (grid[cell] >> 8u) & 0xFFu; }

public uint world_grid_id(uint* grid, uint cell, uint k)
{
    const uint slot = k + 1u;
    const uint word = grid[cell + (slot >> 1u)];
    return (slot & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
}

// a build thread's cell: a group per GROUP^3 block, dispatched (DIM / GROUP)^2 x (DIM / GROUP x cascades)
public struct WorldGridCell
{
    public uint base; // its first word
    public float3 lo;
    public float3 hi;
    public float3 group_lo;
    public float3 group_hi;
};

public WorldGridCell world_grid_build_cell(uint3 gid, uint3 ltid, float3 center, float base_cell, uint cell_words)
{
    const uint blocks_z = DIM / GROUP;
    const uint cascade = gid.z / blocks_z;
    const uint3 block = uint3(gid.xy, gid.z % blocks_z);
    const float4 casc = world_grid_cascade(cascade, center, base_cell);
    const float cell = casc.w;
    const uint3 c = block * GROUP + ltid;

    WorldGridCell w;
    w.base = (((cascade * DIM + c.z) * DIM + c.y) * DIM + c.x) * cell_words;
    w.group_lo = casc.xyz + float3(block * GROUP) * cell;
    w.group_hi = w.group_lo + float(GROUP) * cell;
    w.lo = casc.xyz + float3(c) * cell;
    w.hi = w.lo + cell;
    return w;
}

// a cell's list as its build thread writes it, ids pushed ascending
public struct WorldGridList
{
    public uint n;
    uint first_id;
    uint pending;

    public __init()
    {
        n = 0u;
        first_id = 0u;
        pending = 0u;
    }

    [mutating]
    public void push(uint* grid, uint base, uint id)
    {
        // u16 slot 0 is the count
        const uint slot = n + 1u;
        if (slot == 1u) { first_id = id; }
        else if ((slot & 1u) == 0u) { pending = id; }
        else
        {
            grid[base + (slot >> 1u)] = pending | (id << 16u);
        }
        n++;
    }

    public void finish(uint* grid, uint base, uint extra)
    {
        if (n >= 2u && (n & 1u) == 0u) { grid[base + (n >> 1u)] = pending; }
        grid[base] = n | (extra << 8u) | (first_id << 16u);
    }
};
