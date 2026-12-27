// reflections (reflections.h) below the roughness threshold; rougher surfaces keep the specular ambient.
// 0. cs_reflect_lists: the blocks, the gather's groups and the tiles with something to do, for the other passes'
//    indirect dispatches
// 1. cs_reflect_trace, 1 / scale res: one GGX visible-normal ray per block, from a pixel that cycles through the block.
//    Its radiance: last frame's lit image where the hit is the visible surface there, else the hit shaded
//    (tau_reflection_hit.slang; the radiance cache's cells are too noisy to be looked at); the sky for a miss, none
//    inside geometry; what the hit itself mirrors from one more ray, its hit shaded; through the fog.
//    The SSR variants march the ray through the closest-depth pyramid first and take last frame's lit image at a hit;
//    where the march finds nothing the SSR variant takes the specular ambient, the hybrid one traces the ray
//    (each under a hit fading out towards the screen's edges).
// 2. reflect_gather.slang: the light around the hits, by a short ray from each
// 3. reflect_resolve.slang: cs_reflect_spread, a wide lobe's rays mixed over what it covers; cs_reflect_resolve, full
//    res: the rays around the pixel and a short history
import tau_brdf;
import tau_classes;
import tau_fog;
import tau_gbuffer;
import tau_globals;
import tau_history;
import tau_hit_light;
import tau_irradiance;
import tau_lighting;
import tau_lists;
import tau_noise;
import tau_probes;
import tau_reflect_rays;
import tau_reflection_hit;
import tau_regions;
import tau_rgb9e5;
import tau_screen_ambient;
import tau_sway_rays;
import tau_sky;
import tau_trace;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(ReflectParams, params);

// a group of blocks with this many rays goes as it is
static const uint DENSE_RAYS = 40u;

// the shading normal turned towards the viewer where it faces away
float3 facing_normal(float3 n, float3 ng, float3 v)
{
    const float nv = dot(n, v);
    return nv < 1e-3f ? normalize(n + ng * (1e-3f - nv)) : n;
}

// the closest-depth pyramid's level: 0 the depth itself, level >= 1 the pyramid's mip level - 1 (sizes rounding up)
float ssr_depth(ReflectParams p, int2 cell, int level)
{
    if (level == 0) { return getTexture(p.depth).Load(int3(cell, 0)).r; }
    const int2 size = max((int2(globals.render_size) + (1 << level) - 1) >> level, 1);
    return getTexture(p.hiz).Load(int3(min(cell, size - 1), level - 1)).r;
}

// the march of pos + s l through the screen (Uludag 2014, reverse z): in pixel space with NDC depth and 1 / w, both
// linear along the screen's segment. A cell whose closest surface (the pyramid) lies behind the whole segment through
// it is skipped and the march goes up a level, else down; at full res the ray hits the pixel's surface if it passes
// behind it by less than the thickness. Behind a thicker object the screen doesn't know what the ray hits: a miss.
// The confidence (0: nothing found, fading out towards the screen's edges), the hit pixel and its position
float ssr_march(ReflectParams p, float3 pos, float3 l, out int2 hit_px, out float3 hit_pos)
{
    hit_px = 0;
    hit_pos = 0.0f;
    const float4 c0 = mul(globals.view_proj, float4(pos, 1.0f));
    const float4 cd = mul(globals.view_proj, float4(l, 0.0f));
    float len = TAU_REFL_RAY_MAX;
    // towards the camera: short of the near plane
    if (cd.w < 0.0f) { len = min(len, 0.99f * (c0.w - 1e-3f) / -cd.w); }
    const float4 c1 = c0 + cd * len;
    const float2 size = float2(globals.render_size);
    const float3 p0 = float3((c0.xy / c0.w * 0.5f + 0.5f) * size, c0.z / c0.w);
    const float3 p1 = float3((c1.xy / c1.w * 0.5f + 0.5f) * size, c1.z / c1.w);
    const float iw0 = 1.0f / c0.w, iw1 = 1.0f / c1.w;
    const float3 d = p1 - p0;
    if (dot(d.xy, d.xy) < 1e-6f) { return 0.0f; }
    // the segment clipped to the screen
    float t_end = 1.0f;
    if (d.x > 0.0f) { t_end = min(t_end, (size.x - 0.5f - p0.x) / d.x); }
    if (d.x < 0.0f) { t_end = min(t_end, (0.5f - p0.x) / d.x); }
    if (d.y > 0.0f) { t_end = min(t_end, (size.y - 0.5f - p0.y) / d.y); }
    if (d.y < 0.0f) { t_end = min(t_end, (0.5f - p0.y) / d.y); }
    // t per pixel; the march leaves the origin's pixel
    const float t_px = 1.0f / max(abs(d.x), abs(d.y));
    float t = 1.5f * t_px;
    int level = 0;
    const int top = int(p.hiz_mips);
    for (uint i = 0u; i < TAU_REFL_SSR_STEPS && t < t_end; ++i)
    {
        const float3 at = p0 + d * t;
        const int2 cell = int2(at.xy) >> level;
        const float cs = float(1 << level);
        const float2 lo = float2(cell) * cs, hi = lo + cs;
        const float tx = d.x > 0.0f ? (hi.x - at.x) / d.x : (d.x < 0.0f ? (lo.x - at.x) / d.x : 1e30f);
        const float ty = d.y > 0.0f ? (hi.y - at.y) / d.y : (d.y < 0.0f ? (lo.y - at.y) / d.y : 1e30f);
        const float t_out = min(t + min(tx, ty) + 1e-3f * t_px, t_end);
        const float z_in = at.z, z_out = p0.z + d.z * t_out;
        const float tile = ssr_depth(p, cell, level);
        // in front of everything in the cell (reverse z: larger is closer)
        if (min(z_in, z_out) > tile)
        {
            t = t_out;
            level = min(level + 1, top);
            continue;
        }
        // the segment reaches the cell's closest depth: on to where it does, then a level down
        const float t_cross = d.z < 0.0f && z_in > tile ? t + (z_in - tile) / -d.z : t;
        if (level > 0)
        {
            t = t_cross;
            --level;
            continue;
        }
        const float zh = p0.z + d.z * t_cross;
        const float wr = 1.0f / lerp(iw0, iw1, t_cross);
        // metres the ray is behind the pixel's surface
        const float behind = wr * (1.0f - zh / max(tile, 1e-7f));
        // the sky can't be in front of the ray (kept for safety)
        if (tile <= 0.0f) { return 0.0f; }
        // behind a surface thicker than the tolerance: unknown
        if (behind >= p.ssr_thickness * wr + 0.05f) { return 0.0f; }
        // a surface facing the ray, not the ray's own plane further along
        const float3 sn = oct_decode(getStorageImage(p.normal)[cell].zw);
        if (dot(sn, l) < 0.0f)
        {
            const float2 uv = (float2(cell) + 0.5f) * globals.inv_render_size;
            hit_px = cell;
            hit_pos = world_pos(uv, tile);
            const float2 e = min(uv, 1.0f - uv);
            return saturate(min(e.x, e.y) / 0.05f);
        }
        t = t_out;
    }
    return 0.0f;
}

// last frame's lit image at an SSR hit, in this frame's exposure, and whether the hit moved (its motion vector
// disagrees with the camera's reprojection); false: off last frame's screen
bool ssr_radiance(ReflectParams p, int2 px, float3 hit_pos, out float3 radiance, out bool moving)
{
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
    const float4 pclip = mul(globals.prev_view_proj, float4(hit_pos, 1.0f));
    const float2 cam_uv = history_uv(pclip);
    moving = pclip.w <= 1e-4f || any(abs(cam_uv - prev_uv) * float2(globals.render_size) > 0.5f);
    return prev_color_at(p.prev_color, prev_uv, radiance);
}

struct RayResult
{
    float3 radiance; // pre-exposed
    uint src;        // TAU_REFL_SRC_*
    bool moving;
    float t; // TAU_REFL_MISS_T: the sky
    // how far the hit came since last frame, in the view's frame (moving: it did in a way this does not tell)
    float3 moved;
    // what the irradiance cs_reflect_gather finds at ReflectParams.gather_at is x, 0: none to come
    float3 later;
};

// the sky, black
RayResult no_ray()
{
    RayResult r;
    r.radiance = 0.0f;
    r.src = TAU_REFL_SRC_SKY;
    r.moving = false;
    r.moved = 0.0f;
    r.t = TAU_REFL_MISS_T;
    r.later = 0.0f;
    return r;
}

// a hit rougher than this mirrors its irradiance instead of a ray's light
static const float MIRROR_ROUGH_MAX = 0.4f;

// a hit's irradiance is gathered (cs_reflect_gather), not read from the probes: not through a wider cone, the lobe's
// rays average the probes' patches; and only where the mirror sends on enough to see them, from none at the first share
// to all at the second
static const float GATHER_CONE_MAX = 0.2f;
static const float GATHER_SHARE_MIN = 0.12f;
static const float GATHER_SHARE_FULL = 0.35f;
// a hit darker than this reads the probes all the same
static const float GATHER_ALBEDO_MIN = 0.05f;

// last frame's image at a smooth pixel holds what the camera saw mirrored there, not what the ray does: taken out of
// `radiance` (last frame's reflection x its env BRDF, as the lighting added it), `mirror` what the ray sees there
// instead, as much of it as was taken out. false: a smooth metal, nothing else in it: to be shaded. vp: the hit in the
// view's frame, l the ray's direction there
bool screen_unmirror(ReflectParams p, uint instance, float3 vp, float3 l, inout float3 radiance, out HitMirror mirror)
{
    mirror = no_mirror();
    const float4 clip = mul(globals.view_proj, float4(vp, 1.0f));
    const float2 uv = clip.xy / clip.w * 0.5f + 0.5f;
    const int2 px = int2(uv * float2(globals.render_size));
    const float2 mat = getStorageImage(p.material)[px].rg;
    const float w = traced_weight(mat.x, mat.y);
    // a shaded class lights itself, without the reflections
    if (w <= 0.0f || class_shaded(hit_row(instance).material_class)) { return true; }
    if (mat.y > 0.1f) { return false; }
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 ng = oct_decode(nrm.zw);
    const float3 n = oct_decode(nrm.xy);
    if (p.hist_in != TAU_BINDLESS_NONE)
    {
        const int2 prev = int2((uv + getStorageImage(p.motion)[px].xy) * float2(globals.render_size));
        const float4 h = getStorageImage(p.hist_in)[prev];
        if (h.a > 0.0f)
        {
            radiance = max(radiance - h.rgb * (history_scale() * w) *
                                          env_brdf(n, normalize(globals.camera_pos.xyz - vp), 0.0f, mat.x, 0.0f),
                           0.0f);
            mirror = hit_mirror(ng, n, l, 0.0f, mat.x, 0.0f);
            mirror.weight *= w;
        }
    }
    return true;
}

// the ray traced: last frame's lit image or the hit shaded; the sky for a miss, black inside.
// from_ng: the reflecting surface's; gathers: the hit's irradiance may come later (cs_reflect_gather); pick:
// hit_ambient's. REGIONS: origin, l and from_ng the world's (f), the hit back in the view's frame for the screen
RayResult trace_reflection<let REGIONS : bool>(ReflectParams p, float3 pos, float3 origin, float3 l, float3 from_ng,
                                               float a, float spread, bool gathers, float pick, uint2 q,
                                               RegionFrame f)
{
    RayResult r = no_ray();
    TraceHit hit;
    if (!trace_closest(origin, l, TAU_REFL_RAY_MAX, TAU_RAY_MASK_OPAQUE, hit))
    {
        r.radiance = sky_radiance(l, spread + 2.0f * a) * globals.exposure;
        return r;
    }
    r.t = hit.t;
    // inside geometry: no light to tell of
    if (!hit_from_outside(hit))
    {
        r.src = TAU_REFL_SRC_BACK;
        r.t = -1.0f;
        return r;
    }
    const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
    r.moving = (inst.flags & TAU_INSTANCE_MOVING) != 0u;
    if (r.moving)
    {
        r.moved = hit_moved(hit);
        r.moving = dot(r.moved, r.moved) < 1e-10f;
        if (REGIONS) { r.moved = f.view_dir(r.moved); }
    }
    const float3 hit_pos = origin + l * hit.t;
    float3 hit_ng = hit_facing_normal(hit, l);

    r.src = TAU_REFL_SRC_SCREEN;
    HitMirror mirror = no_mirror();
    const float3 vp = REGIONS ? f.view_point(hit_pos) : hit_pos;
    bool screen = (p.flags & TAU_REFL_NO_SCREEN) == 0u && p.prev_color != TAU_BINDLESS_NONE &&
                  screen_reuse<REGIONS>(p.depth, p.normal, p.motion, p.prev_color, 0u, false, vp,
                                        REGIONS ? f.view_dir(hit_ng) : hit_ng, REGIONS ? f.region : 0u, r.radiance);
    if (screen)
    {
        screen = screen_unmirror(p, hit.instance, vp, REGIONS ? f.view_dir(l) : l, r.radiance, mirror);
        if (REGIONS) { mirror.dir = f.dir(mirror.dir); }
    }
    if (!screen)
    {
        r.radiance = 0.0f;
        r.src = TAU_REFL_SRC_SHADED;
    }
    else if (all(mirror.weight <= 0.0f)) { return r; }
    // a region's hit through its own grids
    const LightRefs lights = REGIONS ? region_lights(p.lights, f.region) : p.lights;
    const DecalRefs decals = REGIONS ? region_decals(p.decals, f.region) : p.decals;
    float footprint = length(pos - globals.camera_pos.xyz) * spread + hit.t * (spread + 2.0f * a);
    float3 at = hit_pos;
    float3 dir = l;
    float3 left_ng = from_ng;
    float3 weight = globals.exposure;
    bool shade = !screen;
    // the hit's light, then that of what it mirrors: one shading for both, a second one inlined costs the whole kernel
    for (uint bounce = 0u; bounce < 2u; ++bounce)
    {
        const float3 free = hit_free(at, hit_ng, dir, hit.t, left_ng);
        if (shade)
        {
            const HitShade h = shade_reflection_hit<VIS_FILTER>(hit, dir, free, footprint, lights, p.shadowed_lights,
                                                                decals, globals.exposure);
            mirror = h.mirror;
            r.radiance += weight * h.radiance;
            // what the last one mirrors: the light around it
            const float3 around = bounce == 1u ? h.albedo + mirror.weight : h.albedo;
            if (gathers && luminance(h.albedo) > GATHER_ALBEDO_MIN)
            {
                r.later = weight * around;
                getStorageImageUint4(p.gather_at)[q] = uint4(asuint(at), packSnorm2x16(oct_encode(hit_ng)));
                // one of the two at most
                gathers = false;
            }
            else if (any(around > 0.0f)) { r.radiance += weight * around * hit_ambient(at, h.n, free, pick); }
        }
        if (bounce == 1u || all(mirror.weight <= 0.0f)) { break; }
        weight *= mirror.weight;
        if (mirror.roughness >= MIRROR_ROUGH_MAX)
        {
            r.radiance += weight * (globals.gi != 0
                                        ? hit_ambient(at, mirror.dir, free)
                                        : sky_specular(mirror.dir, mirror.roughness) * globals.ambient_scale);
            break;
        }
        const float3 start = offset_ray_origin(at, hit_ng);
        dir = mirror.dir;
        const float cone = spread + 2.0f * mirror.roughness * mirror.roughness;
        if (!trace_closest(start, dir, TAU_REFL_RAY_MAX, TAU_RAY_MASK_OPAQUE, hit))
        {
            r.radiance += weight * sky_radiance(dir, cone);
            break;
        }
        // inside geometry
        if (!hit_from_outside(hit)) { break; }
        left_ng = hit_ng;
        at = start + dir * hit.t;
        hit_ng = hit_facing_normal(hit, dir);
        footprint += hit.t * cone;
        gathers = gathers && cone < GATHER_CONE_MAX && any(mirror.weight > GATHER_SHARE_MIN);
        shade = true;
    }
    return r;
}

// the ray's radiance L from its hit t out through the fog to pos, as the screen GI's rays (gi_gather.slang): L T + J
// (1 - T), J the source function at a random point of the ray; off the froxels (none while no fog is in view) the
// medium there under the lights and the probes'. REGIONS: pos and l in the view's frame, the pixel's region's medium.
// later: RayResult.later, x T
float3 reflect_fog<let REGIONS : bool>(int2 px, float3 pos, float3 l, float t, float3 L, inout float3 later)
{
    FogData* fog = fog_data();
    if (fog == nullptr || (fog.flags & TAU_FOG_RAYS) == 0u) { return L; }
    const RegionFrame f = region_frame(uint2(px));
    bool region = false;
    if (REGIONS) { region = f.region != 0u; }
    const float3 wpos = region ? f.point(pos) : pos;
    const float3 wl = region ? f.dir(l) : l;
    const float len = t >= TAU_REFL_MISS_T ? TAU_FOG_FAR : t;
    FogPoint at;
    const float T = exp(-fog_ray(fog, wpos, wl, len, unorm32(pcg3d(uint3(uint2(px), globals.noise_frame)).y), at));
    if (T >= 1.0f) { return L; }
    later *= T;
    float3 J;
    const bool found = region ? virtual_source((FogData*)pc.material_buffer, pos + l * at.s, f.region, J)
                              : froxel_source_current(fog, pos + l * at.s, J);
    if (!found)
    {
        // the light around the point: the probes', the mean of what comes along the ray and against it
        const float3 q = wpos + wl * at.s;
        float3 around = L;
        if (globals.gi != 0)
        {
            GiData* gi = gi_data();
            around = (sample_irradiance_far(gi, q, wl, true, FAR_SETTLED) +
                      sample_irradiance_far(gi, q, -wl, true, FAR_SETTLED)) *
                     (0.5f * globals.exposure / gi_world_exposure(gi));
        }
        J = fog_source(fog, at, q, wl, around, globals.exposure);
    }
    J += fog_dir_source(fog, at, wpos + wl * at.s, wl) * globals.exposure;
    return L * T + J * (1.0f - T);
}

void write_ray(ReflectParams p, uint2 q, RayResult r, float roughness)
{
    if (p.gather != TAU_BINDLESS_NONE) { getStorageImageUint(p.gather)[q] = pack_rgb9e5(r.later); }
    const uint lobe = uint(min(max(roughness, TAU_REFL_ALPHA_MIN) * RAY_ROUGHNESS_STEPS + 0.5f, 127.0f));
    getStorageImage(p.ray_a)[q] = float4(r.radiance, float(r.src * 2u + (r.moving ? 1u : 0u) + 16u * lobe));
    getStorageImage(p.ray_b)[q] = float4(r.moved, r.t);
}

// of a group of blocks: its tiles of 8 x 8 pixels with something that reflects, << 16 the ones to clear; its groups of
// the gather (a bit each), its rays, their place in the list
groupshared uint gs_tiles;
groupshared uint gs_groups;
groupshared uint gs_rays;
groupshared uint gs_ray_base;

// what reflects, a thread per block: the blocks whose pixel this frame does, the gather's groups and the tiles around
// them; no ray in the others. A tile whose history image still holds something from the last time it was written (two
// frames ago) is listed once more: the resolve clears it
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_lists(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint3 local: SV_GroupThreadID,
                      uint gi: SV_GroupIndex)
{
    const ReflectParams p = params;
    uint* lists = (uint*)p.lists;
    if (gi == 0u)
    {
        gs_tiles = 0u;
        gs_groups = 0u;
        gs_rays = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint2 q = tid.xy;
    bool any_traced = false;
    bool ray = false;
    if (all(q < ray_grid(p)))
    {
        RWTexture2D<float4> material = getStorageImage(p.material);
        const int2 own = ray_pixel(p, q);
        for (uint i = 0u; i < p.scale * p.scale; ++i)
        {
            const uint2 px = q * p.scale + uint2(i % p.scale, i / p.scale);
            if (any(px >= globals.render_size)) { continue; }
            const float2 mat = material[px].rg;
            if (traced_weight(mat.x, mat.y) <= 0.0f) { continue; }
            // nothing drawn: 0 there
            if (mat.x <= 0.0f && getTexture(p.depth).Load(int3(px, 0)).r <= 0.0f) { continue; }
            any_traced = true;
            ray = ray || all(int2(px) == own);
        }
        if (!ray) { getStorageImage(p.ray_b)[q] = float4(0.0f, 0.0f, 0.0f, NO_RAY); }
    }
    // the first threads, one per tile: bit 0: last frame's image holds something there, bit 1: the one before, now
    // written
    const uint2 own_tile = gid.xy * p.scale + uint2(gi % p.scale, gi / p.scale);
    const bool tiled = gi < p.scale * p.scale && all(own_tile * TAU_REFL_GROUP < globals.render_size);
    uint last = 0u;
    if (tiled) { last = p.tiles_in != TAU_BINDLESS_NONE ? getStorageImageUint(p.tiles_in)[own_tile] : 3u; }

    const uint2 tile = local.xy * p.scale / TAU_REFL_GROUP;
    const uint shown = any_traced ? 1u << (tile.y * p.scale + tile.x) : 0u;
    const uint stale = (last & 2u) != 0u ? 0x10000u << gi : 0u;
    const uint tiles = WaveActiveBitOr(shown | stale);
    // its gather group, from the group's first block's
    const uint2 g0 = (gid.xy * TAU_REFL_GROUP + gather_shift()) / TAU_REFL_GROUP;
    const uint2 g1 = (q + gather_shift()) / TAU_REFL_GROUP - g0;
    const uint groups = WaveActiveBitOr(ray ? 1u << (g1.y * 2u + g1.x) : 0u);
    const uint rays = WaveActiveCountBits(ray);
    uint at = 0u;
    if (tiles != 0u && WaveIsFirstLane())
    {
        InterlockedOr(gs_tiles, tiles);
        InterlockedOr(gs_groups, groups);
        InterlockedAdd(gs_rays, rays, at);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tiled) { getStorageImageUint(p.tiles_out)[own_tile] = (gs_tiles >> gi & 1u) | (last & 1u) << 1u; }
    if (gs_tiles == 0u) { return; }
    // a list a thread
    const bool dense = gs_rays >= DENSE_RAYS;
    if (gi == 0u && gs_rays != 0u)
    {
        if (dense) { lists[list_base(p, LIST_DENSE) + list_grow(lists, LIST_DENSE, 1u, 1u)] = pack_px(gid.xy); }
        else { gs_ray_base = list_grow(lists, LIST_RAYS, gs_rays, 64u); }
    }
    if (gi == 1u)
    {
        uint m = (gs_tiles | gs_tiles >> 16u) & 0xFFFFu;
        uint to = list_base(p, LIST_TILES) + list_grow(lists, LIST_TILES, countbits(m), 1u);
        for (; m != 0u; m &= m - 1u)
        {
            const uint k = firstbitlow(m);
            lists[to++] = pack_px(gid.xy * p.scale + uint2(k % p.scale, k / p.scale));
        }
    }
    if (gi >= 2u && gi < 6u && (gs_groups >> (gi - 2u) & 1u) != 0u && p.gather != TAU_BINDLESS_NONE)
    {
        const uint2 grid = gather_grid(p);
        const uint2 g = g0 + uint2(gi & 1u, (gi - 2u) >> 1u);
        const uint base = list_base(p, LIST_GATHER);
        uint listed;
        InterlockedOr(lists[base + grid.x * grid.y + g.y * grid.x + g.x], 1u, listed);
        if (listed == 0u) { lists[base + list_grow(lists, LIST_GATHER, 1u, 1u)] = pack_px(g); }
    }
    if (dense || gs_rays == 0u) { return; }
    GroupMemoryBarrierWithGroupSync();
    at = WaveReadLaneFirst(at) + WavePrefixCountBits(ray);
    if (ray) { lists[list_base(p, LIST_RAYS) + gs_ray_base + at] = pack_px(q); }
}

void reflect_trace<let MODE : int, let REGIONS : bool, let FOG : bool, let SWAYS : bool>(uint2 gid, uint thread)
{
    const ReflectParams p = params;
    uint2 tid;
    if (!ray_entry(p, gid, thread, tid)) { return; }
    const int2 px = ray_pixel(p, tid.xy);
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float2 mat = getStorageImage(p.material)[px].rg;
    const float roughness = mat.x;
    if (depth <= 0.0f || traced_weight(mat.x, mat.y) <= 0.0f)
    {
        getStorageImage(p.ray_b)[tid] = float4(0.0f, 0.0f, 0.0f, NO_RAY);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float3 v = normalize(globals.camera_pos.xyz - pos);
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 ng = oct_decode(nrm.zw);
    const float3 n = facing_normal(oct_decode(nrm.xy), ng, v);

    const float a = lobe_alpha(roughness);
    const float2 u = screen_noise_strided(tid.xy, NOISE_REFLECT);
    float3 tb, bb;
    make_basis(n, tb, bb);
    const float3 h = sample_ggx_vndf(float3(dot(v, tb), dot(v, bb), dot(v, n)), a, u);
    float3 l = reflect(-v, tb * h.x + bb * h.y + n * h.z);
    // above the geometric surface
    if (dot(l, ng) <= 0.0f) { l = reflect(l, ng); }

    const DrawnLod lod = drawn_lod(p.clusters, getStorageImageUint(p.vis)[px]);
    const float3 origin = offset_ray_origin(pos, ng, lod);
    // the pixel's cone (at ray resolution) plus the lobe's spread: radians, and metres at the hit
    const float spread = globals.pixel_spread * float(p.scale);

    // the march first: a hit away from the screen's edges needs no ray
    float conf = 0.0f;
    RayResult ssr = no_ray();
    ssr.src = TAU_REFL_SRC_SSR;
    if (MODE != TAU_REFL_MODE_RAYS && p.prev_color != TAU_BINDLESS_NONE)
    {
        int2 hit_px;
        float3 hit_pos;
        conf = ssr_march(p, origin, l, hit_px, hit_pos);
        // another region's pixel shows another world
        if (REGIONS && conf > 0.0f && pixel_region(uint2(hit_px)) != pixel_region(uint2(px))) { conf = 0.0f; }
        if (conf > 0.0f)
        {
            if (ssr_radiance(p, hit_px, hit_pos, ssr.radiance, ssr.moving)) { ssr.t = length(hit_pos - pos); }
            else { conf = 0.0f; }
        }
    }
    RayResult r;
    if (MODE != TAU_REFL_MODE_RAYS && conf >= 1.0f) { r = ssr; }
    else if (MODE == TAU_REFL_MODE_SSR)
    {
        // the specular ambient the lighting shows without reflections, under the fading hit
        float3 diffuse, env;
        if (REGIONS)
        {
            const RegionFrame f = region_frame(uint2(px));
            ambient_light<true>(p.ambient, p.depth, px, f.point(pos), ng, f.dir(n), f.dir(v), roughness, f.region,
                                diffuse, env);
        }
        else { ambient_light<false>(p.ambient, p.depth, px, pos, ng, n, v, roughness, 0u, diffuse, env); }
        r = ssr;
        r.radiance = lerp(env * globals.exposure, ssr.radiance, conf);
        // mostly not the hit: not its distance and motion
        if (conf <= 0.5f)
        {
            r.src = TAU_REFL_SRC_ENV;
            r.moving = false;
            r.t = TAU_REFL_MISS_T;
        }
    }
    else
    {
        RegionFrame f;
        if (REGIONS) { f = region_frame(uint2(px)); }
        const float2 picks = noise_bytes(store_noise(uint3(tid.xy, 0u), NOISE_HIT_GATHER).x).xy;
        const bool gathers = p.gather != TAU_BINDLESS_NONE && 2.0f * a < GATHER_CONE_MAX &&
                             (mat.y > 0.1f || env_brdf(n, v, 0.0f, roughness, 0.0f).g >
                                                  lerp(GATHER_SHARE_MIN, GATHER_SHARE_FULL, picks.y));
        float3 start = REGIONS ? f.point(origin) : origin;
        if (SWAYS) { start = drawn_ray_origin<true>(REGIONS ? f.point(pos) : pos, REGIONS ? f.dir(ng) : ng, lod); }
        r = trace_reflection<REGIONS>(p, pos, start, REGIONS ? f.dir(l) : l,
                                      REGIONS ? f.dir(ng) : ng, a, spread, gathers, picks.x, tid.xy, f);
        // hybrid: the ray under the fading hit
        if (MODE == TAU_REFL_MODE_HYBRID && conf > 0.0f)
        {
            r.radiance = lerp(r.radiance, ssr.radiance, conf);
            r.later *= 1.0f - conf;
            if (conf > 0.5f)
            {
                r.src = TAU_REFL_SRC_SSR;
                r.moving = ssr.moving;
                r.moved = 0.0f;
                r.t = ssr.t;
            }
        }
    }
    // SSR's fallback is this pixel's own ambient: no way through the fog
    if (FOG && r.t >= 0.0f && r.src != TAU_REFL_SRC_ENV)
    {
        r.radiance = reflect_fog<REGIONS>(px, origin, l, r.t, r.radiance, r.later);
    }
    if (!all(isfinite(r.radiance))) { r.radiance = 0.0f; }
    if (!all(isfinite(r.later))) { r.later = 0.0f; }
    write_ray(p, tid.xy, r, roughness);
}

// switches: REGIONS the view has regions (regions.h), FOG a medium the rays go through (volumetrics::gi_rays),
// SWAYS the world has plants (sway_t)
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_reflect_trace<let REGIONS : bool, let FOG : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                                     uint gi: SV_GroupIndex)
{ reflect_trace<TAU_REFL_MODE_RAYS, REGIONS, FOG, SWAYS>(gid.xy, gi); }

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_reflect_trace_ssr<let REGIONS : bool, let FOG : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                                         uint gi: SV_GroupIndex)
{ reflect_trace<TAU_REFL_MODE_SSR, REGIONS, FOG, SWAYS>(gid.xy, gi); }

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_reflect_trace_hybrid<let REGIONS : bool, let FOG : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                                            uint gi: SV_GroupIndex)
{ reflect_trace<TAU_REFL_MODE_HYBRID, REGIONS, FOG, SWAYS>(gid.xy, gi); }
