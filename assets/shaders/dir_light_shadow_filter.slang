// the directional light's PCSS visibility in passes of its own (dir_light_shadow_filter.cpp), after the cascades and
// before the lighting, so it converges in its own history with or without TAA:
//   cs_dir_light_vis: the cascades' min / max pyramid decides most pixels; the others PCSS, its taps rotated per frame;
//     -1 where the directional light does not reach the surface
//   cs_dir_light_tiles: the 8x8 tiles the temporal pass works on
//   cs_dir_light_rays: a ray to a point of the light's disc where the penumbra is finer than the cascade's texels and
//     outside the cascades
//   cs_dir_light_temporal: last frame's visibility reprojected and clamped to this frame's 3x3 range, a short history
//     in frames (n_max); flat neighbourhoods take this frame's value
//   cs_dir_light_vis_view: the debug view
import tau_globals;
import tau_history;
import tau_lists;
import tau_view;
import tau_gbuffer;
import tau_lighting;
import tau_noise;
import tau_regions;
import tau_shadow;
import tau_sway_rays;
import tau_trace;
import tau_color;

#include "tau/rhi/shader_shared.h"

// camera relative
float3 view_rel(uint2 px, float depth)
{
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    return world_rel(uv, depth);
}

TAU_PARAMS(DirLightVisParams, params);

// what a tile's raw values are: 0, 1 (both exact, from the min / max pyramid), a sample
static const uint TILE_SHADOWED = 1u;
static const uint TILE_LIT = 2u;
static const uint TILE_SAMPLED = 4u;

// how much longer the history gets where nothing moves on the screen
static const float STILL_HISTORY = 2.0f;
// frames until a surface's own samples are enough
static const float YOUNG = 4.0f;

// DirLightVisParams.lists: two lists' indirect groups and counts, the pixels of the rays, then the temporal pass's
// tiles (tau_lists.slang)
static const uint LIST_RAYS = 0u;
static const uint LIST_TILES = 1u;

// a pixel of the ray list and how many rays it gets (1 to MAX_RAYS)
static const uint MAX_RAYS = 4u;
uint pack_rays(uint2 px, uint rays) { return px.x | px.y << 15u | (rays - 1u) << 30u; }
uint2 rays_pixel(uint v) { return uint2(v & 0x7FFFu, (v >> 15u) & 0x7FFFu); }
uint rays_count(uint v) { return (v >> 30u) + 1u; }

uint2 tile_grid() { return (globals.render_size + 7u) / 8u; }
uint list_base(uint list)
{ return 2u * TAU_LIST_HEAD + (list == LIST_RAYS ? 0u : 64u * tile_grid().x * tile_grid().y); }

groupshared uint gs_tile;

// a ray to a point of the directional light's disc, length m long; SWAYS: the world has plants (tau_sway_rays)
float dir_light_ray<let SWAYS : bool>(float3 pos, float3 ng, float2 noise, float length, DrawnLod lod)
{
    const float3 l = globals.dir_light_direction.xyz;
    const float3 t1 = normalize(cross(l, abs(l.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f)));
    const float3 t2 = cross(l, t1);
    const float r = globals.dir_light_tan * sqrt(noise.x);
    const float a = noise.y * (2.0f * PI);
    const float3 dir = normalize(l + t1 * (r * cos(a)) + t2 * (r * sin(a)));
    const float facing = dot(dir, ng);
    if (facing <= 0.0f) { return 0.0f; }
    // as far off the surface, but along the ray: along the normal it moves the shadow's edge, the more the flatter the
    // light, and the maps' edges beside it do not
    const float off = ray_offset(pos);
    const float along = off / max(facing, 0.1f);
    const float3 start = drawn_ray_origin<SWAYS>(pos, ng, lod) + dir * along - ng * min(along * facing, off);
    return trace_visible(start, dir, length, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
}

// a pixel's surface in the world, the cascades it reads
struct ShadowPoint
{
    float3 pos;
    float3 ng;
    DirLightMaps maps;
};

// REGIONS: a region pixel's position and normal carried to the world (regions.h)
ShadowPoint shadow_point<let REGIONS : bool>(DirLightVisParams p, uint2 px, float depth)
{
    ShadowPoint s;
    s.pos = globals.camera_pos.xyz + view_rel(px, depth);
    s.ng = oct_decode(getStorageImage(p.normal)[px].zw);
    s.maps = dir_light_maps();
    if (REGIONS)
    {
        const RegionFrame f = region_frame(px);
        s.pos = f.point(s.pos);
        s.ng = f.dir(s.ng);
        s.maps = region_dir_light_maps(f.region);
    }
    return s;
}

// switch: REGIONS the view has regions
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_vis<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    const DirLightVisParams p = params;
    const uint2 px = tid.xy;
    if (gi == 0u) { gs_tile = 0u; }
    GroupMemoryBarrierWithGroupSync();
    const bool inside = all(px < globals.render_size);
    const float depth = inside ? getTexture(p.depth).Load(int3(px, 0)).r : 0.0f;
    // < 0: no light reaches
    float v = -1.0f;
    uint kind = 0u;
    // of the pixel's ray
    float length = 0.0f;
    uint ray_count = 1u;
    if (depth > 0.0f)
    {
        const ShadowPoint s = shadow_point<REGIONS>(p, px, depth);
        if (dot(s.ng, globals.dir_light_direction.xyz) > 0.0f)
        {
            const uint minmax = s.maps.minmax != TAU_BINDLESS_NONE ? s.maps.minmax : p.minmax;
            float width;
            const bool exact = dir_light_shadow_pcss(s.maps, s.pos, s.ng, px, minmax, v, length, width);
            // one per three pixels of half the edge's width on the screen, wider where the light is flat on the surface:
            // on a thinner edge the grain of one does not show
            const float pixel = globals.pixel_spread * distance(view_rel(px, depth), float3(0.0f));
            const float facing = max(dot(s.ng, globals.dir_light_direction.xyz), 0.1f);
            ray_count = clamp(uint(ceil(width / (3.0f * pixel * facing))), 1u, MAX_RAYS);
            kind = !exact ? TILE_SAMPLED : v > 0.0f ? TILE_LIT : TILE_SHADOWED;
        }
    }
    if (inside) { getStorageImage(p.raw)[px] = float4(v, length, 0.0f, 0.0f); }
    const bool ray = length > 0.0f;
    const uint rays = WaveActiveCountBits(ray);
    if (rays > 0u)
    {
        uint* lists = (uint*)p.lists;
        uint at = 0u;
        if (WaveIsFirstLane()) { at = list_grow(lists, LIST_RAYS, rays, 64u); }
        at = WaveReadLaneFirst(at) + WavePrefixCountBits(ray);
        if (ray) { lists[list_base(LIST_RAYS) + at] = pack_rays(px, ray_count); }
    }
    kind = WaveActiveBitOr(kind);
    if (WaveIsFirstLane()) { InterlockedOr(gs_tile, kind); }
    GroupMemoryBarrierWithGroupSync();
    const uint tile = gs_tile;
    if (gi == 0u) { getStorageImageUint(p.tiles)[gid.xy] = tile; }
    // final where the tiles around are alike (the temporal pass leaves them out); the count is full: any history
    // clamps to this
    if (inside && (tile & TILE_SAMPLED) == 0u)
    {
        getStorageImage(p.hist_out)[px] = float4(v, v < 0.0f ? 1.0f : p.n_max, 0.0f, 0.0f);
    }
}

// the tiles the temporal pass works on: not fully lit, not fully shadowed, or next to one that differs
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_tiles(uint3 tid: SV_DispatchThreadID)
{
    const DirLightVisParams p = params;
    const int2 grid = int2(tile_grid());
    const int2 tile = int2(tid.xy);
    if (any(tile >= grid)) { return; }
    RWTexture2D<uint> tiles = getStorageImageUint(p.tiles);
    const uint own = tiles[tile];
    uint around = own;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++) { around |= tiles[clamp(tile + int2(x, y), 0, grid - 1)]; }
    }
    const bool alike = around == TILE_SHADOWED || around == TILE_LIT;
    if (own != 0u && !alike)
    {
        uint* lists = (uint*)p.lists;
        lists[list_base(LIST_TILES) + list_grow(lists, LIST_TILES, 1u, 1u)] = pack_px(tid.xy);
    }
}

// switches: REGIONS the view has regions, SWAYS the world has plants
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_dir_light_rays<let REGIONS : bool, let SWAYS : bool>(uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    const DirLightVisParams p = params;
    uint* lists = (uint*)p.lists;
    const uint at = list_group(gid.xy) * 64u + gi;
    if (at >= list_count(lists, LIST_RAYS)) { return; }
    const uint entry = lists[list_base(LIST_RAYS) + at];
    const uint2 px = rays_pixel(entry);
    const ShadowPoint s = shadow_point<REGIONS>(p, px, getTexture(p.depth).Load(int3(px, 0)).r);
    const uint id = p.vis != TAU_BINDLESS_NONE ? getStorageImageUint(p.vis)[px] : TAU_VIS_NONE;
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    const float2 r = raw[px].xy;
    const uint rays = rays_count(entry);
    const float2 noise = screen_noise(px, NOISE_SHADOW);
    const DrawnLod lod = drawn_lod(p.clusters, id);
    float vis = 0.0f;
    for (uint i = 0; i < rays; i++)
    {
        const float2 at = float2((float(i) + noise.x) / float(rays), frac(noise.y + float(i) * 0.61803399f));
        vis += dir_light_ray<SWAYS>(s.pos, s.ng, at, r.y, lod);
    }
    vis *= r.x / float(rays);
    raw[px] = float4(vis, 0.0f, 0.0f, 0.0f);
}

// last frame's visibility and frame count; a texel the directional light did not reach (V < 0) is not averaged in
struct ShadowHistory : IHistoryRead
{
    RWTexture2D<float4> hist;
    float hv;
    float hvw;
    float hn;
    float hw;

    [mutating]
    void add(int2 q, float w)
    {
        const float2 h = hist[q].xy;
        const float cw = h.x >= 0.0f ? w : 0.0f;
        hv += h.x * cw;
        hvw += cw;
        hn += h.y * w;
        hw += w;
    }
}

// switch: REGIONS the view has regions (regions.h): the range and history of the pixel's region only
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_temporal<let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID)
{
    const DirLightVisParams p = params;
    uint* lists = (uint*)p.lists;
    const uint tile = list_group(gid.xy);
    if (tile >= list_count(lists, LIST_TILES)) { return; }
    const uint2 pixel = unpack_px(lists[list_base(LIST_TILES) + tile]) * 8u + gtid.xy;
    if (any(pixel >= globals.render_size)) { return; }
    const int2 px = int2(pixel);
    const int2 last = int2(globals.render_size) - 1;
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    RWTexture2D<float4> out = getStorageImage(p.hist_out);
    const float v = raw[px].x;
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f || v < 0.0f)
    {
        out[px] = float4(v, 1.0f, 0.0f, 0.0f);
        return;
    }
    // this frame's 3x3 range (lit samples only)
    float lo = 1.0f;
    float hi = 0.0f;
    const uint region = REGIONS ? pixel_region(pixel) : 0u;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            const int2 q = clamp(px + int2(x, y), 0, last);
            if (REGIONS && pixel_region(uint2(q)) != region) { continue; }
            const float r = raw[q].x;
            if (r >= 0.0f)
            {
                lo = min(lo, r);
                hi = max(hi, r);
            }
        }
    }
    // flat (fully lit or shadowed around): any history clamps to this frame's value, the count is full. Rays
    // around too: a wider range for them lets a moving camera's resampling carry light into the shadow
    if (lo == hi)
    {
        out[px] = float4(v, p.n_max, 0.0f, 0.0f);
        return;
    }
    if ((p.flags & TAU_DIR_LIGHT_VIS_HISTORY) == 0u)
    {
        out[px] = float4(v, 1.0f, 0.0f, 0.0f);
        return;
    }

    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = globals.camera_pos.xyz + view_rel(pixel, depth);
    const float3 ng = oct_decode(getStorageImage(p.normal)[px].zw);
    const float2 motion = getStorageImage(p.motion)[px].xy;
    // jitter-free: a still camera reads its own pixel's history
    ShadowHistory r = { getStorageImage(p.hist_in), 0.0f, 0.0f, 0.0f, 0.0f };
    const GBufferGuide<false> guide = dir_light_history_guide(p.prev_depth, p.prev_normal, pos, ng);
    const float2 at = history_pixel(uv, motion);
    // no texel of the surface: the jitter swapped it at an edge (leaves), the texels around have it
    if (REGIONS)
    {
        const RegionGuide<GBufferGuide<false> > in_region = region_guide(guide, region, 1u, uint2(0u));
        history_fetch(in_region, r, at, last + 1);
        if (r.hw <= 1e-3f) { history_near(in_region, r, at, last + 1); }
    }
    else
    {
        history_fetch(guide, r, at, last + 1);
        if (r.hw <= 1e-3f) { history_near(guide, r, at, last + 1); }
    }
    float2 o = float2(v, 1.0f);
    if (r.hn < YOUNG * r.hw || r.hw <= 1e-3f)
    {
        // new: one ray is lit or dark, the surface's around it too
        float2 sum = float2(v, 1.0f);
        for (uint i = 0; i < 9; ++i)
        {
            const int2 q = clamp(px + int2(i % 3u, i / 3u) - 1, 0, last);
            const float s = raw[q].x;
            if (all(q == px) || s < 0.0f || (REGIONS && pixel_region(uint2(q)) != region)) { continue; }
            if (abs(getTexture(p.depth).Load(int3(q, 0)).r / depth - 1.0f) < 0.01f) { sum += float2(s, 1.0f); }
        }
        o.x = sum.x / sum.y;
    }
    const float now = o.x;
    if (r.hw > 1e-3f)
    {
        // a pixel on a sharp edge is lit or dark by the frame: longer where the picture stands still
        const float px_moved = length(motion * float2(globals.render_size));
        const float n = min(r.hn / r.hw + 1.0f, p.n_max * lerp(STILL_HISTORY, 1.0f, saturate(px_moved * 8.0f)));
        if (r.hvw > 1e-3f) { o.x = lerp(clamp(r.hv / r.hvw, lo, hi), now, 1.0f / n); }
        o.y = n;
    }
    // rounded stochastically: the history's small steps survive the half float
    o.x = round_half_stochastic(o.x, noise_bytes(store_noise(uint3(pixel, 0u), NOISE_ROUND_SHADOW).x).x);
    out[px] = float4(o, 0.0f, 0.0f);
}

// the directional light's visibility as the lighting sees it, grey (the filter's mask, else the inline PCF or the ray),
// dark red where the directional light does not reach the surface, blue tinted outside the cascades (one ray there); a
// region pixel in its world with the cascades it reads
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_vis_view(uint3 tid: SV_DispatchThreadID)
{
    // GbufferViewParams.albedo: the filter's visibility, 0: none
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }
    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const RegionFrame f = region_frame(tid.xy);
        const float3 pos = f.point(globals.camera_pos.xyz + view_rel(tid.xy, d));
        const float3 ng = f.dir(oct_decode(getStorageImage(p.normal)[tid.xy].zw));
        const DirLightMaps dm = region_dir_light_maps(f.region);
        const bool reached =
            (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u && dot(ng, globals.dir_light_direction.xyz) > 0.0f;
        const DrawnLod lod = drawn_lod(p.clusters, p.vis != TAU_BINDLESS_NONE ? getStorageImageUint(p.vis)[tid.xy] : TAU_VIS_NONE);
        const float v = p.albedo != TAU_BINDLESS_NONE ? getStorageImage(p.albedo)[tid.xy].x
                      : reached         ? dir_light_visibility(dm, pos, ng, lod)
                                        : -1.0f;
        if (v < 0.0f) { c = float3(0.25f, 0.0f, 0.0f); }
        else
        {
            float share;
            const bool mapped =
                (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u && dir_light_cascade_at(dm, pos, share) >= 0;
            c = mapped ? float3(v) : float3(0.6f, 0.7f, 1.0f) * v;
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}
