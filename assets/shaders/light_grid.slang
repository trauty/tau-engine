// the light grid (tau_lighting.slang reads it), around the main view: a group per 4^3 block of cells. Coarse: each
// light's range sphere against the group's box, CHUNK slots at a time, the touching ones' spheres cached in
// groupshared (a single chunk keeps them) and set in a bit array per kind. Fine: each thread lists the lights whose
// sphere touches its cell in slot order, point / spot lights first, then the area lights (their count the header's
// extra). A cell touched by more than TAU_LIGHT_GRID_MAX_PER_CELL keeps the most important: its group sorts its
// candidates once by light_importance against the group's box (at most SORT_MAX, the rest in slot order left out), and
// the cell takes the first it touches in that order, point / spot lights, then the area lights. Without culling
// (TAU_LIGHT_GRID_NO_CULLING) every live light touches every cell
import tau_globals;
import tau_sampling;
import tau_trace;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const uint CHUNK = 512u;
static const uint BIT_WORDS = CHUNK / 32u;
static const uint GROUP = TAU_WORLD_GRID_GROUP;
static const uint GROUP_THREADS = GROUP * GROUP * GROUP;
static const uint CAP = TAU_LIGHT_GRID_MAX_PER_CELL;
static const uint SORT_MAX = 1024u;
// [kind][word]: point / spot, area
groupshared uint gs_bits[2u * BIT_WORDS];
// position, range
groupshared float4 gs_sphere[CHUNK];
// importance (15 bits of its float, descending) | kind << 16 | slot
groupshared uint gs_keys[SORT_MAX];
groupshared uint gs_count;
groupshared uint gs_over;

bool sphere_aabb(float3 c, float r, float3 lo, float3 hi)
{
    float3 d = max(max(lo - c, c - hi), 0.0);
    return dot(d, d) <= r * r;
}

// a light's weight in a box: its intensity (a rect's face-on) over the squared distance to the centre, flat within
// half the box
float light_importance(Light* l, float3 center, float half_size)
{
    const float3 d = l.position - center;
    return luminance(l.color) / max(dot(d, d), half_size * half_size);
}

// the coarse pass of chunk start: the group's touching lights' bits and spheres (all: every live light)
void fill_chunk(LightRefs r, uint start, uint count, WorldGridCell cell, uint lindex, bool all)
{
    for (uint w = lindex; w < 2u * BIT_WORDS; w += GROUP_THREADS) { gs_bits[w] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lindex; i < count; i += GROUP_THREADS)
    {
        Light* l = (Light*)r.lights + start + i;
        const float4 sphere = float4(l.position, l.range);
        // released slots: range 0
        if (sphere.w > 0.0f && (all || sphere_aabb(sphere.xyz, sphere.w, cell.group_lo, cell.group_hi)))
        {
            gs_sphere[i] = sphere;
            const uint kind = (l.flags & TAU_LIGHT_AREA) != 0u ? 1u : 0u;
            InterlockedOr(gs_bits[kind * BIT_WORDS + (i >> 5u)], 1u << (i & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP)]
void cs_light_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lindex: SV_GroupIndex)
{
    const LightGridParams p = *(LightGridParams*)pc.object_buffer;
    const LightRefs r = p.lights;
    // no culling: every live light touches every cell
    const bool all = (p.flags & TAU_LIGHT_GRID_NO_CULLING) != 0u;
    const WorldGridCell cell =
        world_grid_build_cell(gid, ltid, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS);
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;
    if (lindex == 0u)
    {
        gs_over = 0u;
        gs_count = 0u;
    }

    WorldGridList list = WorldGridList(CAP);
    // point / spot lights, then the area lights
    const uint passes = (r.flags & TAU_LIGHT_REFS_AREA) != 0u ? 2u : 1u;
    const bool resident = r.count <= CHUNK;
    uint first_area = 0u;
    for (uint pass = 0u; pass < passes; pass++)
    {
        if (pass == 1u) { first_area = list.listed(); }
        for (uint start = 0u; start < r.count; start += CHUNK)
        {
            const uint count = min(r.count - start, CHUNK);
            if (!resident || pass == 0u) { fill_chunk(r, start, count, cell, lindex, all); }
            for (uint w = 0u; w < (count + 31u) / 32u; w++)
            {
                uint mask = gs_bits[pass * BIT_WORDS + w];
                while (mask != 0u)
                {
                    const uint bit = firstbitlow(mask);
                    mask &= mask - 1u;
                    const uint i = w * 32u + bit;
                    const float4 sphere = gs_sphere[i];
                    if (all || sphere_aabb(sphere.xyz, sphere.w, cell.lo, cell.hi))
                    {
                        list.push(grid, cell.base, start + i);
                    }
                }
            }
            // the next chunk overwrites the cache
            if (!resident) { GroupMemoryBarrierWithGroupSync(); }
        }
    }
    // touching the cell, listed or not
    const uint touching = list.n;
    if (touching > CAP) { gs_over = 1u; }
    GroupMemoryBarrierWithGroupSync();

    if (gs_over != 0u)
    {
        // the group's candidates by importance against its box
        const float3 center = 0.5f * (cell.group_lo + cell.group_hi);
        const float half_size = 0.5f * (cell.group_hi.x - cell.group_lo.x);
        for (uint start = 0u; start < r.count; start += CHUNK)
        {
            const uint count = min(r.count - start, CHUNK);
            if (!resident) { fill_chunk(r, start, count, cell, lindex, all); }
            for (uint i = lindex; i < count; i += GROUP_THREADS)
            {
                const uint word = i >> 5u, b = 1u << (i & 31u);
                const uint kind = (gs_bits[BIT_WORDS + word] & b) != 0u ? 1u : 0u;
                if (((gs_bits[word] | gs_bits[BIT_WORDS + word]) & b) == 0u) { continue; }
                uint at;
                InterlockedAdd(gs_count, 1u, at);
                if (at < SORT_MAX)
                {
                    // positive floats order like their bits
                    const uint imp = asuint(light_importance(lights + start + i, center, half_size));
                    gs_keys[at] = (imp & 0xFFFE0000u) | (kind << 16u) | (start + i);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        // a bitonic sort, descending, over the next power of two (zero keys pad the end)
        const uint n = min(gs_count, SORT_MAX);
        uint size = 1u;
        while (size < n) { size <<= 1u; }
        for (uint i = n + lindex; i < size; i += GROUP_THREADS) { gs_keys[i] = 0u; }
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 2u; k <= size; k <<= 1u)
        {
            for (uint j = k >> 1u; j > 0u; j >>= 1u)
            {
                for (uint i = lindex; i < size; i += GROUP_THREADS)
                {
                    const uint q = i ^ j;
                    if (q > i)
                    {
                        const uint a = gs_keys[i], b = gs_keys[q];
                        // descending within blocks of k whose bit k is clear, ascending in the others
                        if (((i & k) == 0u) == (a < b))
                        {
                            gs_keys[i] = b;
                            gs_keys[q] = a;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }

        if (touching > CAP)
        {
            list = WorldGridList(CAP);
            for (uint pass = 0u; pass < passes; pass++)
            {
                if (pass == 1u) { first_area = list.listed(); }
                // the first CAP the cell touches, this kind's
                uint seen = 0u;
                for (uint s = 0u; s < n && seen < CAP; s++)
                {
                    const uint key = gs_keys[s];
                    const uint id = key & 0xFFFFu;
                    float4 sphere;
                    if (resident) { sphere = gs_sphere[id]; }
                    else { sphere = float4(lights[id].position, lights[id].range); }
                    if (!all && !sphere_aabb(sphere.xyz, sphere.w, cell.lo, cell.hi)) { continue; }
                    seen++;
                    if (((key >> 16u) & 1u) == pass) { list.push(grid, cell.base, id); }
                }
            }
        }
    }
    list.finish(grid, cell.base, passes == 2u ? list.listed() - first_area : 0u, touching > CAP);
    world_grid_stat((uint*)p.counters, touching, CAP);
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
