// camera centred cascaded world grids (shader_shared.h "world grids"): the cascades, a cell's lookup and its u16 list;
// the light, decal and reflection probe grids differ in cell size, words per cell, cap and what a full cell keeps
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

// the header word: count (bits 0-6), TAU_WORLD_GRID_OVERFLOW (7), extra (8-15), the first id (16-31)
public uint world_grid_count(uint* grid, uint cell) { return cell == ~0u ? 0u : grid[cell] & 0x7Fu; }
public uint world_grid_extra(uint* grid, uint cell) { return cell == ~0u ? 0u : (grid[cell] >> 8u) & 0xFFu; }
public bool world_grid_overflow(uint* grid, uint cell)
{ return cell != ~0u && (grid[cell] & TAU_WORLD_GRID_OVERFLOW) != 0u; }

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
    // the box of the cells a finer cascade covers: no lookup ends in them (world_grid_cell)
    public float3 covered_lo;
    public float3 covered_hi;

    public bool covered() { return all(lo >= covered_lo) && all(hi <= covered_hi); }
    // a sphere that touches no other cell
    public bool covers(float3 c, float r) { return all(c - r > covered_lo) && all(c + r < covered_hi); }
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
    w.covered_lo = 0.0f;
    w.covered_hi = 0.0f;
    if (cascade > 0u)
    {
        const float3 finer = (world_grid_cascade(cascade - 1u, center, base_cell).xyz - casc.xyz) / cell;
        w.covered_lo = casc.xyz + ceil(finer) * cell;
        // a lookup at the finer one's far side may round out of it: not its last cell
        w.covered_hi = casc.xyz + (ceil(finer + float(DIM / 2u)) - 1.0f) * cell;
    }
    return w;
}

// a cell's list as its build thread writes it: every push counted, the first `cap` written in push order
public struct WorldGridList
{
    public uint n;
    uint cap;
    uint first_id;
    uint pending;

    public __init(uint list_cap)
    {
        n = 0u;
        cap = list_cap;
        first_id = 0u;
        pending = 0u;
    }

    public uint listed() { return min(n, cap); }

    [mutating]
    public void push(uint* grid, uint base, uint id)
    {
        // u16 slot 0 is the header's count
        const uint slot = n + 1u;
        n++;
        if (slot > cap) { return; }
        if (slot == 1u) { first_id = id; }
        else if ((slot & 1u) == 0u) { pending = id; }
        else
        {
            grid[base + (slot >> 1u)] = pending | (id << 16u);
        }
    }

    // overflow: more entries touch the cell than the list holds
    public void finish(uint* grid, uint base, uint extra, bool overflow)
    {
        const uint count = listed();
        if (count >= 2u && (count & 1u) == 0u) { grid[base + (count >> 1u)] = pending; }
        grid[base] = count | (overflow ? TAU_WORLD_GRID_OVERFLOW : 0u) | (extra << 8u) | (first_id << 16u);
    }
};

// a build thread's cell into the build's stat words (TAU_WORLD_GRID_STAT_*): touching, listed or not; every lane of
// the wave calls it
public void world_grid_stat(uint* counters, uint touching, uint cap)
{
    const uint overflowing = WaveActiveCountBits(touching > cap);
    const uint most = WaveActiveMax(touching);
    if (WaveIsFirstLane())
    {
        if (overflowing > 0u) { InterlockedAdd(counters[TAU_WORLD_GRID_STAT_OVERFLOW], overflowing); }
        if (most > 0u) { InterlockedMax(counters[TAU_WORLD_GRID_STAT_MAX], most); }
    }
}
