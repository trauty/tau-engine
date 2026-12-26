// the light grid (tau_lighting.slang reads it), around the main view: a group per 4^3 block of cells. Coarse: each
// light's range sphere against the group's box, CHUNK slots at a time, the touching ones' spheres cached in
// groupshared (a single chunk keeps them) and set in a bit array per kind. Fine: each thread lists the lights whose
// sphere touches its cell in slot order, point / spot lights first, then the area lights (their count the header's
// extra). A cell touched by more than TAU_LIGHT_GRID_MAX_PER_CELL keeps the most important: its group sorts its
// candidates once by light_importance against the group's box (at most SORT_MAX, the rest in slot order left out), and
// the cell takes the first it touches in that order, point / spot lights, then the area lights. Without culling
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
