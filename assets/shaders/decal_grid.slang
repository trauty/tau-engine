// the decal grid (tau_decals.slang): a group per 4^3 block of cells. Coarse: each decal's world box against the
// group's box into a groupshared bit array, TAU_WORLD_GRID_CHUNK decals at a time. Fine: each thread walks the set
// bits from the top of the stack down (the last chunk, the highest id first) and lists the decals whose oriented box
// touches its cell: a full cell keeps the top TAU_DECAL_GRID_MAX_PER_CELL, the reader blends them back to front
import tau_decals;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const uint CHUNK = TAU_WORLD_GRID_CHUNK;
static const uint BIT_WORDS = CHUNK / 32u;
static const uint GROUP = TAU_WORLD_GRID_GROUP;
static const uint GROUP_THREADS = GROUP * GROUP * GROUP;
groupshared uint gs_bits[BIT_WORDS];

DecalGridParams params() { return *(DecalGridParams*)pc.object_buffer; }

// the cell [lo, hi] against the decal's box ([0,1]^3 in decal space): the cell's centre and half extent carried into
// decal space (the box of the transformed box: conservative)
bool cell_touches_decal(DecalRecord* d, float3 lo, float3 hi)
{
    const float3 c = 0.5f * (lo + hi);
    const float3 e = 0.5f * (hi - lo);
    const float4 r0 = d.to_decal[0];
    const float4 r1 = d.to_decal[1];
    const float4 r2 = d.to_decal[2];
    const float3 q = float3(dot(r0.xyz, c) + r0.w, dot(r1.xyz, c) + r1.w, dot(r2.xyz, c) + r2.w);
    const float3 qe = float3(dot(abs(r0.xyz), e), dot(abs(r1.xyz), e), dot(abs(r2.xyz), e));
    return all(abs(q - 0.5f) <= 0.5f + qe);
}

[shader("compute")]
[numthreads(TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP)]
void cs_decal_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lindex: SV_GroupIndex)
{
    const DecalGridParams p = params();
    const DecalRefs r = p.decals;
    const WorldGridCell cell =
        world_grid_build_cell(gid, ltid, p.decals.center, TAU_DECAL_GRID_BASE_CELL, TAU_DECAL_GRID_CELL_WORDS);
    float4* bounds = (float4*)p.bounds;
    uint* grid = (uint*)r.grid;

    WorldGridList list = WorldGridList(TAU_DECAL_GRID_MAX_PER_CELL);
    // a cell no lookup ends in stays empty: the coarse ones around the view would list the whole level
    const bool read = !cell.covered();
    const uint chunks = (r.count + CHUNK - 1u) / CHUNK;
    for (uint c = chunks; c > 0u; c--)
    {
        const uint start = (c - 1u) * CHUNK;
        const uint count = min(r.count - start, CHUNK);
        const uint words = (count + 31u) / 32u;
        for (uint w = lindex; w < words; w += GROUP_THREADS) { gs_bits[w] = 0u; }
        GroupMemoryBarrierWithGroupSync();

        for (uint i = lindex; i < count; i += GROUP_THREADS)
        {
            const float4 lo = bounds[2u * (start + i)];
            const float4 hi = bounds[2u * (start + i) + 1u];
            if (all(lo.xyz <= cell.group_hi) && all(hi.xyz >= cell.group_lo))
            {
                InterlockedOr(gs_bits[i >> 5u], 1u << (i & 31u));
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint w = words; w > 0u; w--)
        {
            uint mask = read ? gs_bits[w - 1u] : 0u;
            while (mask != 0u)
            {
                const uint bit = firstbithigh(mask);
                mask &= ~(1u << bit);
                const uint id = start + (w - 1u) * 32u + bit;
                const float4 lo = bounds[2u * id];
                const float4 hi = bounds[2u * id + 1u];
                if (any(lo.xyz > cell.hi) || any(hi.xyz < cell.lo) ||
                    !cell_touches_decal((DecalRecord*)r.decals + id, cell.lo, cell.hi))
                {
                    continue;
                }
                list.push(grid, cell.base, id);
            }
        }
        // the next chunk clears the bits
        GroupMemoryBarrierWithGroupSync();
    }
    list.finish(grid, cell.base, 0u, list.n > TAU_DECAL_GRID_MAX_PER_CELL);
    world_grid_stat((uint*)p.counters, list.n, TAU_DECAL_GRID_MAX_PER_CELL);
}
