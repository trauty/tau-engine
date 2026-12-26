// the light grid (tau_lighting.slang reads it), around the main view. cs_light_grid, a group per 4^3 block of cells:
// the lights whose range sphere touches the block's box in slot order, point / spot lights first, then the area lights;
// each thread lists those that touch its cell (the area lights' count the header's extra). A block with more than
// TAU_LIGHT_GRID_MAX_PER_CELL of them is cs_light_grid_crowded's, a group per cell: a cell touched by more than it
// holds keeps the most important (light_importance against its block's box). Without culling
// (TAU_LIGHT_GRID_NO_CULLING) every live light touches every cell
import tau_gbuffer;
import tau_globals;
import tau_lighting;
import tau_lights;
import tau_lists;
import tau_regions;
import tau_shadow;
import tau_trace;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

// cs_light_tiles'
TAU_PARAMS(LightTilesParams, params);

static const uint GROUP = TAU_WORLD_GRID_GROUP;
static const uint GROUP_THREADS = GROUP * GROUP * GROUP;
static const uint CAP = TAU_LIGHT_GRID_MAX_PER_CELL;
// lights a crowded cell chooses from, any more are left out
static const uint CROWD_MAX = 1024u;
groupshared uint gs_count;
// kind << 16 | slot (kind 1: area), as found and in list order
groupshared uint gs_found[CAP];
groupshared uint gs_order[CAP];
// position, range, in list order
groupshared float4 gs_sphere[CAP];
// a crowded cell's: importance (15 bits of its float) << 17 | kind << 16 | slot
groupshared uint gs_keys[CROWD_MAX];
// per bit of the threshold, the keys that reach it
groupshared uint gs_reach_count[32];
groupshared uint gs_picked_count;
groupshared uint gs_picked[CAP];
groupshared uint gs_area;
// the cell's u16s
groupshared uint gs_ids[CAP + 1u];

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

// slot i's sphere touches the box and a cell some lookup ends in; released slots: range 0
bool light_touches(float4 sphere, WorldGridCell cell, float3 lo, float3 hi, bool all)
{
    return sphere.w > 0.0f &&
           (all || (sphere_aabb(sphere.xyz, sphere.w, lo, hi) && !cell.covers(sphere.xyz, sphere.w)));
}

uint light_kind(Light* l) { return (l.flags & TAU_LIGHT_AREA) != 0u ? 1u : 0u; }

[shader("compute")]
[numthreads(TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP)]
void cs_light_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID, uint lindex: SV_GroupIndex)
{
    const LightGridParams p = *(LightGridParams*)pc.object_buffer;
    const LightRefs r = p.lights;
    const bool all = (p.flags & TAU_LIGHT_GRID_NO_CULLING) != 0u;
    const WorldGridCell cell =
        world_grid_build_cell(gid, ltid, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS);
    Light* lights = (Light*)r.lights;
    if (lindex == 0u) { gs_count = 0u; }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lindex; i < r.count; i += GROUP_THREADS)
    {
        Light* l = lights + i;
        if (light_touches(float4(l.position, l.range), cell, cell.group_lo, cell.group_hi, all))
        {
            uint at;
            InterlockedAdd(gs_count, 1u, at);
            if (at < CAP) { gs_found[at] = (light_kind(l) << 16u) | i; }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const uint n = gs_count;
    if (n > CAP)
    {
        if (lindex == 0u)
        {
            uint* crowded = (uint*)p.crowded;
            const uint at = list_grow(crowded, 0u, GROUP_THREADS, 1u) / GROUP_THREADS;
            crowded[TAU_LIST_HEAD + at] = gid.x | (gid.y << 8u) | (gid.z << 16u);
        }
        return;
    }
    if (lindex < n)
    {
        const uint found = gs_found[lindex];
        uint rank = 0u;
        for (uint i = 0u; i < n; i++) { rank += gs_found[i] < found ? 1u : 0u; }
        Light* l = lights + (found & 0xFFFFu);
        gs_order[rank] = found;
        gs_sphere[rank] = float4(l.position, l.range);
    }
    GroupMemoryBarrierWithGroupSync();

    uint* grid = (uint*)r.grid;
    WorldGridList list = WorldGridList(CAP);
    uint area = 0u;
    // a cell no lookup ends in stays empty
    if (all || !cell.covered())
    {
        for (uint i = 0u; i < n; i++)
        {
            const float4 sphere = gs_sphere[i];
            if (!all && !sphere_aabb(sphere.xyz, sphere.w, cell.lo, cell.hi)) { continue; }
            const uint light = gs_order[i];
            list.push(grid, cell.base, light & 0xFFFFu);
            area += light >> 16u;
        }
    }
    list.finish(grid, cell.base, area, false);
    world_grid_stat((uint*)p.counters, list.n, CAP);
}

// a goes before b in a cell's list: point / spot lights first, then the more important (over) or the lower slot
bool goes_before(uint a, uint b, bool over)
{
    const uint ka = (a >> 16u) & 1u, kb = (b >> 16u) & 1u;
    if (ka != kb) { return ka < kb; }
    return over ? a > b : (a & 0xFFFFu) < (b & 0xFFFFu);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_light_grid_crowded(uint3 gid: SV_GroupID, uint lindex: SV_GroupIndex)
{
    const LightGridParams p = *(LightGridParams*)pc.object_buffer;
    const LightRefs r = p.lights;
    const bool all = (p.flags & TAU_LIGHT_GRID_NO_CULLING) != 0u;
    const uint group = list_group(gid.xy);
    const uint block = ((uint*)p.crowded)[TAU_LIST_HEAD + group / GROUP_THREADS];
    const uint k = group % GROUP_THREADS;
    const WorldGridCell cell = world_grid_build_cell(uint3(block & 0xFFu, (block >> 8u) & 0xFFu, block >> 16u),
                                                     uint3(k % GROUP, k / GROUP % GROUP, k / (GROUP * GROUP)), r.center,
                                                     TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS);
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;
    if (!all && cell.covered())
    {
        if (lindex == 0u) { grid[cell.base] = 0u; }
        return;
    }
    if (lindex == 0u)
    {
        gs_count = 0u;
        gs_picked_count = 0u;
        gs_area = 0u;
    }
    if (lindex < 32u) { gs_reach_count[lindex] = 0u; }
    gs_ids[lindex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    const float3 center = 0.5f * (cell.group_lo + cell.group_hi);
    const float half_size = 0.5f * (cell.group_hi.x - cell.group_lo.x);
    for (uint i = lindex; i < r.count; i += 64u)
    {
        Light* l = lights + i;
        if (!light_touches(float4(l.position, l.range), cell, cell.lo, cell.hi, all)) { continue; }
        uint at;
        InterlockedAdd(gs_count, 1u, at);
        if (at < CROWD_MAX)
        {
            // positive floats order like their bits
            const uint importance = asuint(light_importance(l, center, half_size));
            gs_keys[at] = (importance & 0xFFFE0000u) | (light_kind(l) << 16u) | i;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const uint touching = gs_count;
    const uint n = min(touching, CROWD_MAX);
    const bool over = touching > CAP;
    // the CAP-th largest key, bit by bit
    uint threshold = 0u;
    for (uint b = 0u; b < 31u && over; b++)
    {
        const uint next = threshold | (0x40000000u >> b);
        uint reach = 0u;
        for (uint i = lindex; i < n; i += 64u) { reach += gs_keys[i] >= next ? 1u : 0u; }
        if (reach > 0u) { InterlockedAdd(gs_reach_count[b], reach); }
        GroupMemoryBarrierWithGroupSync();
        if (gs_reach_count[b] >= CAP) { threshold = next; }
    }
    for (uint i = lindex; i < n; i += 64u)
    {
        if (gs_keys[i] < threshold) { continue; }
        uint at;
        InterlockedAdd(gs_picked_count, 1u, at);
        gs_picked[at] = gs_keys[i];
    }
    GroupMemoryBarrierWithGroupSync();
    const uint listed = gs_picked_count;
    if (lindex < listed)
    {
        const uint key = gs_picked[lindex];
        uint rank = 0u;
        for (uint i = 0u; i < listed; i++) { rank += goes_before(gs_picked[i], key, over) ? 1u : 0u; }
        // u16 0 is the header's
        gs_ids[rank + 1u] = key & 0xFFFFu;
        if ((key & 0x10000u) != 0u) { InterlockedAdd(gs_area, 1u); }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lindex < TAU_LIGHT_GRID_CELL_WORDS && 2u * lindex <= listed)
    {
        const uint header = listed | (over ? TAU_WORLD_GRID_OVERFLOW : 0u) | (gs_area << 8u);
        grid[cell.base + lindex] = (lindex == 0u ? header : gs_ids[2u * lindex]) | (gs_ids[2u * lindex + 1u] << 16u);
    }
    world_grid_stat((uint*)p.counters, lindex == 0u ? touching : 0u, CAP);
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

// a tile into a list, a group each
void list_tile(uint64_t lists, uint tile)
{
    uint* list = (uint*)lists;
    list[TAU_LIST_HEAD + list_grow(list, 0u, 1u, 1u)] = tile;
}

groupshared uint gs_pick;
groupshared uint gs_rays;
// a cell's pixels: their positions' and geometric normals' boxes, as order-preserving bits
groupshared uint gs_lo[6];
groupshared uint gs_hi[6];
groupshared uint gs_reach[2];

// floats' order as uints
uint float_order(float f)
{
    const uint u = asuint(f);
    return (u & 0x80000000u) != 0u ? ~u : u | 0x80000000u;
}

float order_float(uint u) { return asfloat((u & 0x80000000u) != 0u ? u & 0x7FFFFFFFu : ~u); }

// the largest dot product of a vector in [a0, a1] and one in [b0, b1]
float max_dot(float3 a0, float3 a1, float3 b0, float3 b1)
{
    const float3 m = max(max(a0 * b0, a0 * b1), max(a1 * b0, a1 * b1));
    return m.x + m.y + m.z;
}

// the light may reach a surface in the box lo .. hi whose geometric normal lies in n0 .. n1; shadows: past its shadow
// map too (no untested light takes the tested ones' visibility here); conservative
bool light_reaches(Light* record, LightShape* shape, float3 lo, float3 hi, float3 n0, float3 n1, bool shadows)
{
    // the rest of the record only for the few in range
    const float3 at = record.position;
    const float range = record.range;
    if (range <= 0.0f || !sphere_aabb(at, range * 1.0001f + 1e-4f, lo, hi)) { return false; }
    // the way to the light, every point of the box; an area light's corners up to extent past its centre
    const float3 t0 = at - hi;
    const float3 t1 = at - lo;
    const Light light = *record;
    const float extent = light_is_area(light) ? length(shape.axis) + 2.0f * shape.half_height : 0.0f;
    const float slack = 1e-3f + 1e-4f * range;
    if (max_dot(n0, n1, t0, t1) + extent < -slack) { return false; }
    // a rectangle lights one side
    if ((light.flags & TAU_LIGHT_RECT) != 0u && max_dot(-light.direction, -light.direction, t0, t1) < -slack)
    {
        return false;
    }
    if (light_is_spot(light))
    {
        // the box's sphere against the cone
        const float cos_o = saturate(-light.spot_offset / light.spot_scale);
        const float sin_o = sqrt(max(1.0f - cos_o * cos_o, 0.0f));
        const float3 d = 0.5f * (lo + hi) - light.position;
        const float along = dot(d, light.direction);
        const float across = sqrt(max(dot(d, d) - along * along, 0.0f));
        if (-light.spot_offset / light.spot_scale > 0.0f &&
            across * cos_o - along * sin_o > 0.5f * length(hi - lo) + slack)
        {
            return false;
        }
    }
    if (shadows && (light.flags & TAU_LIGHT_NO_SHADOW) == 0u && light.shadow_fade >= 1.0f)
    {
        const float3 k = min(min(n0 * t0, n0 * t1), min(n1 * t0, n1 * t1));
        if (local_shadow_blocks(light, -t1, -t0, k.x + k.y + k.z)) { return false; }
    }
    return true;
}

// the tiles worth cs_light_tiles<LISTED>, a thread per tile: two of its pixels stand for all of them, one of the others
// in a cell with more lights walks its whole list, which gives the same light
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_light_tiles_pick<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const LightTilesParams p = params;
    const uint2 tiles = (globals.render_size + TAU_LIGHT_TILE - 1u) / TAU_LIGHT_TILE;
    if (any(tid.xy >= tiles)) { return; }
    uint count = 0u;
    for (uint i = 0u; i < 2u; ++i)
    {
        const uint2 px = tid.xy * TAU_LIGHT_TILE + (i == 0u ? 2u : 5u);
        const float depth = all(px < globals.render_size) ? getTexture(p.depth).Load(int3(px, 0)).r : 0.0f;
        if (depth <= 0.0f) { continue; }
        float3 pos = world_pos((float2(px) + 0.5f) * globals.inv_render_size, depth);
        LightRefs r = p.lights;
        if (REGIONS)
        {
            const RegionFrame f = region_frame(px);
            pos = f.point(pos);
            r = region_lights(r, f.region);
        }
        count = max(count, world_grid_count((uint*)r.grid, light_grid_cell(r, pos)));
    }
    const uint index = tid.y * tiles.x + tid.x;
    if (count <= TAU_LIGHT_TILE_MANY)
    {
        *(uint4*)((uint*)p.out + index * TAU_LIGHT_TILE_WORDS) = ~0u;
        return;
    }
    list_tile(p.picked, index);
}

// DirectLight's light tiles (TAU_LIGHT_TILE_*): for each of the first cells the tile's pixels lie in (in order of their
// keys) a thread per light of the cell's list tests it against those pixels' box; the lights left out would have added
// nothing. A later cell and one with few lights are left out, their pixels walk the whole list. rays: the tiles where a
// light may take a shadow ray, listed for cs_direct_rays. LISTED: a group per tile cs_light_tiles_pick took
[shader("compute")]
[numthreads(TAU_LIGHT_TILE, TAU_LIGHT_TILE, 1)]
void cs_light_tiles<let REGIONS : bool, let LISTED : bool>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID,
                                                           uint lindex: SV_GroupIndex)
{
    const LightTilesParams p = params;
    const uint tiles_x = (globals.render_size.x + TAU_LIGHT_TILE - 1u) / TAU_LIGHT_TILE;
    uint index = gid.y * tiles_x + gid.x;
    // the last row of groups may run past the list
    bool taken = true;
    const uint few = LISTED ? TAU_LIGHT_TILE_MANY : TAU_LIGHT_TILE_FEW;
    if (LISTED)
    {
        uint* picked = (uint*)p.picked;
        const uint slot = list_group(gid.xy);
        taken = slot < list_count(picked, 0u);
        index = taken ? picked[TAU_LIST_HEAD + slot] : 0u;
    }
    const uint2 px = uint2(index % tiles_x, index / tiles_x) * TAU_LIGHT_TILE + ltid.xy;
    uint* tile = (uint*)p.out + index * TAU_LIGHT_TILE_WORDS;
    uint key = ~0u;
    // on a cell's border, where the lighting may round to the other side: in every cell's box
    bool edge = false;
    // its cell may not be among the tile's
    bool untold = false;
    // position, geometric normal
    float v[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (taken && all(px < globals.render_size))
    {
        const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
        if (depth > 0.0f)
        {
            float3 pos = world_pos((float2(px) + 0.5f) * globals.inv_render_size, depth);
            float3 ng = oct_decode(getStorageImage(p.normal)[px].zw);
            LightRefs r = p.lights;
            uint region = 0u;
            if (REGIONS)
            {
                const RegionFrame f = region_frame(px);
                pos = f.point(pos);
                ng = f.dir(ng);
                region = f.region;
                r = region_lights(r, region);
            }
            const float eps = 1e-4f + 1e-5f * length(pos - r.center);
            const uint cell = light_grid_cell(r, pos);
            edge = light_grid_cell(r, pos - eps) != light_grid_cell(r, pos + eps);
            const uint count = world_grid_count((uint*)r.grid, cell);
            if (count > few) { key = cell | (region << TAU_LIGHT_TILE_REGION_SHIFT); }
            untold = edge || (count > 0u && count <= few);
            [unroll]
            for (uint i = 0u; i < 3u; ++i)
            {
                v[i] = pos[i];
                v[i + 3u] = ng[i];
            }
        }
    }

    if (lindex == 0u) { gs_rays = 0u; }
    uint cells = 0u;
    for (; cells < TAU_LIGHT_TILE_CELLS && (p.flags & TAU_LIGHT_TILES_ALL) == 0u; ++cells)
    {
        if (lindex == 0u)
        {
            gs_pick = ~0u;
            gs_reach[0] = 0u;
            gs_reach[1] = 0u;
        }
        if (lindex < 6u)
        {
            gs_lo[lindex] = ~0u;
            gs_hi[lindex] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        const uint wave_key = WaveActiveMin(key);
        if (WaveIsFirstLane()) { InterlockedMin(gs_pick, wave_key); }
        GroupMemoryBarrierWithGroupSync();
        const uint pick = gs_pick;
        if (pick == ~0u) { break; }

        const bool mine = key == pick || edge;
        [unroll]
        for (uint i = 0u; i < 6u; ++i)
        {
            const uint lo = WaveActiveMin(mine ? float_order(v[i]) : ~0u);
            const uint hi = WaveActiveMax(mine ? float_order(v[i]) : 0u);
            if (WaveIsFirstLane())
            {
                InterlockedMin(gs_lo[i], lo);
                InterlockedMax(gs_hi[i], hi);
            }
        }
        if (key == pick) { key = ~0u; }
        GroupMemoryBarrierWithGroupSync();

        LightRefs r = p.lights;
        if (REGIONS) { r = region_lights(r, pick >> TAU_LIGHT_TILE_REGION_SHIFT); }
        uint* grid = (uint*)r.grid;
        const uint cell = pick & ((1u << TAU_LIGHT_TILE_REGION_SHIFT) - 1u);
        if (lindex < world_grid_count(grid, cell))
        {
            const uint id = world_grid_id(grid, cell, lindex);
            const float3 lo = float3(order_float(gs_lo[0]), order_float(gs_lo[1]), order_float(gs_lo[2]));
            const float3 hi = float3(order_float(gs_hi[0]), order_float(gs_hi[1]), order_float(gs_hi[2]));
            const float3 n0 = float3(order_float(gs_lo[3]), order_float(gs_lo[4]), order_float(gs_lo[5]));
            const float3 n1 = float3(order_float(gs_hi[3]), order_float(gs_hi[4]), order_float(gs_hi[5]));
            Light* light = (Light*)r.lights + id;
            if (light_reaches(light, (LightShape*)r.shapes + id, lo, hi, n0, n1,
                              (p.flags & TAU_LIGHT_TILES_SHADOWS) != 0u))
            {
                if (light_may_ray(*light, (p.flags & TAU_LIGHT_TILES_UNTESTED) != 0u)) { gs_rays = 1u; }
                InterlockedOr(gs_reach[lindex >> 5u], 1u << (lindex & 31u));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lindex == 0u)
        {
            tile[cells] = pick;
            tile[TAU_LIGHT_TILE_CELLS + 2u * cells] = gs_reach[0];
            tile[TAU_LIGHT_TILE_CELLS + 2u * cells + 1u] = gs_reach[1];
        }
        // before the next cell's reset
        GroupMemoryBarrierWithGroupSync();
    }
    if (p.rays != 0u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (WaveActiveAnyTrue(key != ~0u || untold) && WaveIsFirstLane()) { gs_rays = 1u; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lindex != 0u || !taken) { return; }
    for (; cells < TAU_LIGHT_TILE_CELLS; ++cells) { tile[cells] = ~0u; }
    if (p.rays == 0u || gs_rays == 0u) { return; }
    list_tile(p.rays, index);
}
