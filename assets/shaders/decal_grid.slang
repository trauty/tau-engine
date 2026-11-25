// the decal grid (tau_decals.slang): a group per 4^3 block of cells. Coarse: each decal's world box against the
// group's box into a groupshared bit array, TAU_DECAL_GRID_CHUNK decals at a time (in order, so the lists come out
// ascending). Fine: each thread walks the set bits and keeps the decals whose oriented box touches its cell.
import tau_decals;

#include "tau/rhi/shader_shared.h"

static const uint CHUNK = TAU_DECAL_GRID_CHUNK;
static const uint BIT_WORDS = CHUNK / 32u;
static const uint GROUP = TAU_DECAL_GRID_GROUP;
static const uint GROUP_THREADS = GROUP * GROUP * GROUP;
static const uint DIM = TAU_DECAL_GRID_DIM;
groupshared uint gs_bits[BIT_WORDS];

DecalRefs refs() { return *(DecalRefs*)pc.object_buffer; }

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
[numthreads(TAU_DECAL_GRID_GROUP, TAU_DECAL_GRID_GROUP, TAU_DECAL_GRID_GROUP)]
void cs_decal_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lindex: SV_GroupIndex)
{
    const DecalRefs r = refs();
    const uint blocks_z = DIM / GROUP;
    const uint cascade = gid.z / blocks_z;
    const uint3 block = uint3(gid.xy, gid.z % blocks_z);
    const float4 casc = decal_cascade(cascade, globals.camera_pos.xyz);
    const float cell = casc.w;
    float4* bounds = (float4*)r.bounds;
    uint* grid = (uint*)r.grid;

    const float3 group_lo = casc.xyz + float3(block * GROUP) * cell;
    const float3 group_hi = group_lo + float(GROUP) * cell;
    const uint3 c = block * GROUP + ltid;
    const uint base = (((cascade * DIM + c.z) * DIM + c.y) * DIM + c.x) * TAU_DECAL_GRID_CELL_WORDS;
    const float3 cell_lo = casc.xyz + float3(c) * cell;
    const float3 cell_hi = cell_lo + cell;

    uint n = 0u;
    uint first_id = 0u;
    uint pending = 0u;
    for (uint start = 0u; start < r.count; start += CHUNK)
    {
        const uint count = min(r.count - start, CHUNK);
        const uint words = (count + 31u) / 32u;
        for (uint w = lindex; w < words; w += GROUP_THREADS) { gs_bits[w] = 0u; }
        GroupMemoryBarrierWithGroupSync();

        for (uint i = lindex; i < count; i += GROUP_THREADS)
        {
            const float4 lo = bounds[2u * (start + i)];
            const float4 hi = bounds[2u * (start + i) + 1u];
            if (all(lo.xyz <= group_hi) && all(hi.xyz >= group_lo)) { InterlockedOr(gs_bits[i >> 5u], 1u << (i & 31u)); }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint w = 0u; w < words; w++)
        {
            uint mask = gs_bits[w];
            while (mask != 0u && n < TAU_DECAL_GRID_MAX_PER_CELL)
            {
                const uint bit = firstbitlow(mask);
                mask &= mask - 1u;
                const uint id = start + w * 32u + bit;
                const float4 lo = bounds[2u * id];
                const float4 hi = bounds[2u * id + 1u];
                if (any(lo.xyz > cell_hi) || any(hi.xyz < cell_lo) ||
                    !cell_touches_decal((DecalRecord*)r.decals + id, cell_lo, cell_hi))
                {
                    continue;
                }
                // u16 slot 0 holds the count
                const uint slot = n + 1u;
                if (slot == 1u) { first_id = id; }
                else if ((slot & 1u) == 0u) { pending = id; }
                else { grid[base + (slot >> 1u)] = pending | (id << 16u); }
                n++;
            }
        }
        // the next chunk clears the bits
        GroupMemoryBarrierWithGroupSync();
    }
    if (n >= 2u && (n & 1u) == 0u) { grid[base + (n >> 1u)] = pending; }
    grid[base] = n | (first_id << 16u);
}
