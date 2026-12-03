// the light grid (tau_lighting.slang reads it), around the main view: a group per 4^3 block of cells. Coarse: each
// light's range sphere against the group's box into a groupshared bit array, TAU_WORLD_GRID_CHUNK slots at a time (in
// order, so the lists come out ascending). Fine: each thread keeps the lights whose sphere touches its cell, the lowest
// TAU_LIGHT_GRID_MAX_PER_CELL slots; a cell touched by more counts as an overflow. Area lights take a second pass after
// the others: listed last, dropped first in a full cell
import tau_globals;
import tau_trace;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const uint CHUNK = TAU_WORLD_GRID_CHUNK;
static const uint BIT_WORDS = CHUNK / 32u;
static const uint GROUP = TAU_WORLD_GRID_GROUP;
static const uint GROUP_THREADS = GROUP * GROUP * GROUP;
groupshared uint gs_bits[BIT_WORDS];

bool sphere_aabb(float3 c, float r, float3 lo, float3 hi)
{
    float3 d = max(max(lo - c, c - hi), 0.0);
    return dot(d, d) <= r * r;
}

[shader("compute")]
[numthreads(TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP)]
void cs_light_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lindex: SV_GroupIndex)
{
    const LightGridParams p = *(LightGridParams*)pc.object_buffer;
    const LightRefs r = p.lights;
    const WorldGridCell cell =
        world_grid_build_cell(gid, ltid, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS);
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;

    WorldGridList list = WorldGridList();
    // touching the cell, listed or not
    uint touching = 0u;
    // point/spot lights, then the area lights: listed last, their count in the header's extra
    const uint passes = (r.flags & TAU_LIGHT_REFS_AREA) != 0u ? 2u : 1u;
    uint first_area = 0u;
    for (uint pass = 0u; pass < passes; pass++)
    {
        const bool area = pass == 1u;
        if (area) { first_area = list.n; }
        for (uint start = 0u; start < r.count; start += CHUNK)
        {
            const uint count = min(r.count - start, CHUNK);
            const uint words = (count + 31u) / 32u;
            for (uint w = lindex; w < words; w += GROUP_THREADS) { gs_bits[w] = 0u; }
            GroupMemoryBarrierWithGroupSync();

            for (uint i = lindex; i < count; i += GROUP_THREADS)
            {
                Light* l = lights + start + i;
                const float range = l.range;
                // released slots: range 0
                if (range > 0.0f && ((l.flags & TAU_LIGHT_AREA) != 0u) == area &&
                    sphere_aabb(l.position, range, cell.group_lo, cell.group_hi))
                {
                    InterlockedOr(gs_bits[i >> 5u], 1u << (i & 31u));
                }
            }
            GroupMemoryBarrierWithGroupSync();

            for (uint w = 0u; w < words; w++)
            {
                uint mask = gs_bits[w];
                while (mask != 0u)
                {
                    const uint bit = firstbitlow(mask);
                    mask &= mask - 1u;
                    const uint id = start + w * 32u + bit;
                    Light* l = lights + id;
                    if (!sphere_aabb(l.position, l.range, cell.lo, cell.hi)) { continue; }
                    if (list.n < TAU_LIGHT_GRID_MAX_PER_CELL) { list.push(grid, cell.base, id); }
                    touching++;
                }
            }

            GroupMemoryBarrierWithGroupSync();
        }
    }
    list.finish(grid, cell.base, passes == 2u ? list.n - first_area : 0u);

    uint* counters = (uint*)p.counters;
    const uint overflowing = WaveActiveCountBits(touching > list.n);
    const uint most = WaveActiveMax(touching);
    if (WaveIsFirstLane())
    {
        if (overflowing > 0u) { InterlockedAdd(counters[TAU_LIGHT_GRID_STAT_OVERFLOW], overflowing); }
        if (most > 0u) { InterlockedMax(counters[TAU_LIGHT_GRID_STAT_MAX], most); }
    }
}

// per light slot, the distance from its centre to the nearest geometry: 26 rays (axes, face and cube diagonals) up to
// what the cap can use (radius / 0.9 + 1 cm), a group per light, a ray per lane; area lights and released slots none
groupshared uint gs_clearance;

[shader("compute")]
[numthreads(32, 1, 1)]
void cs_light_clearance(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    const LightClearanceParams p = *(LightClearanceParams*)pc.object_buffer;
    const uint i = gid.x;
    if (i >= p.count) { return; }
    const Light l = ((Light*)p.lights)[i];
    const float reach = l.radius / 0.9f + 0.01f;
    if (lane == 0u) { gs_clearance = asuint(reach); }
    GroupMemoryBarrierWithGroupSync();
    // lanes 0-25: the 27 offsets of a 3x3x3 block without its centre (13)
    if (lane < 26u && l.range > 0.0f && (l.flags & TAU_LIGHT_AREA) == 0u && l.radius > 0.0f)
    {
        const uint k = lane < 13u ? lane : lane + 1u;
        const int3 o = int3(int(k % 3u) - 1, int(k / 3u % 3u) - 1, int(k / 9u) - 1);
        TraceHit h;
        // positive floats order like their bits
        if (trace_closest(l.position, normalize(float3(o)), reach, 0xFFu, h))
        {
            InterlockedMin(gs_clearance, asuint(h.t));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) { ((float*)p.out)[i] = asfloat(gs_clearance); }
}
