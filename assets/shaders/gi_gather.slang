// the screen GI's gather (gi_screen.h): one cosine ray per gather texel, from this frame's pick in its block. The hit's
// radiance, in order: last frame's lit image where the hit is the visible surface there (up to SCREEN_MAX m), the
// radiance cache (hits from outside, lookup only), the hit's material at a coarse texture level x the probes just in
// front of it (a hit from outside the cache misses; inside geometry stays black); past its handoff (8 m, farther out k
// spacings of the texel's cascade: TAU_GI_HANDOFF_*) the far field there, a miss that far field blended into the sky.
// Projected into the luma SH pair and blended into last frame's denoised pair, pre-exposed. The views read the raw
// gather's nearest texel at each pixel, or the full-res GI
import tau_fog;
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_history;
import tau_hit_material;
import tau_irradiance;
import tau_lighting;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_sampling;
import tau_sky;
import tau_trace;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

// last frame's denoised pair
struct GatherHistory : IHistoryRead
{
    uint sh;
    uint l1;
    float4 hs;
    float2 hl;
    float hw;

    [mutating]
    void add(int2 q, float w)
    {
        hs += getStorageImage(sh)[q] * w;
        hl += getStorageImage(l1)[q].xy * w;
        hw += w;
    }
}

// last frame's denoised pair, reprojected (bilinear over the blocks' centres, each texel tested against its guide),
// under this frame's ray at 1 / (n + 1): n the full-res GI's frame count there, capped at n_max (n_dyn on a mover or
// for a ray that saw one). The denoise filters the blend into the next frame's history: a recursive filter. REGIONS:
// texels of the pixel's region (region) only
void blend_history<let REGIONS : bool>(GiGatherParams p, int2 px, float2 uv, float3 pos, float3 ng, bool dyn_ray,
                                       uint region, inout float4 sh, inout float2 l1)
{
    const float2 motion = getStorageImage(p.motion)[px].xy;
    const float2 prev_uv = uv + motion;
    const GiHistory last = gi_history(pos, motion);
    // a texel stands for its block: a still camera reads its own texel (by the picks, a half-texel step a frame spread
    // it over its neighbours, metres from afar)
    const float2 centre = (float2(px / int(p.scale) * int(p.scale)) + 0.5f * float(p.scale)) * globals.inv_render_size;
    const float2 pp = (history_pixel(centre, motion) - (0.5f * float(p.scale) - 0.5f)) / float(p.scale);
    const GuideHistory guide = { getStorageImageUint(p.prev_guide), last.expect, last.tol, ng };
    GatherHistory r = { p.prev_sh, p.prev_l1, 0.0f, 0.0f, 0.0f };
    if (REGIONS)
    {
        // last frame's texel q held its pick then
        history_fetch(region_guide(guide, region, p.scale, gather_pick(p.scale, globals.noise_frame - 1u)), r, pp,
                      int2(gather_size(p.scale)));
    }
    else { history_fetch(guide, r, pp, int2(gather_size(p.scale))); }
    if (r.hw <= 1e-3f || any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return; }
    const float n_cap = last.mover || dyn_ray ? min(p.n_dyn, p.n_max) : p.n_max;
    const float n_full = getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].a;
    const float w_cur = 1.0f / (clamp(n_full, 0.0f, n_cap - 1.0f) + 1.0f);
    // last frame's exposure into this one's
    const float rescale = history_scale();
    // one bad texel never spreads through the history
    const float4 bs = lerp(r.hs / r.hw * rescale, sh, w_cur);
    const float2 bl = lerp(r.hl / r.hw * rescale, l1, w_cur);
    if (all(isfinite(bs))) { sh = bs; }
    if (all(isfinite(bl))) { l1 = bl; }
}

void write_out(GiGatherParams p, uint2 gp, float4 sh, float2 l1, float hit_t, uint src, float age)
{
    // rounded stochastically: the history's small blends survive the half floats
    const uint3 nz = store_noise(uint3(gp, 0u), NOISE_ROUND_GI_GATHER);
    getStorageImage(p.sh)[gp] = round_half_stochastic(sh, noise_bytes(nz.x));
    getStorageImage(p.l1) [gp] = float4(round_half_stochastic(l1, noise_bytes(nz.y).xy), 0.0f, 0.0f);
    getStorageImageUint(p.aux) [gp] = aux_pack(hit_t, src, age);
}

// compat's copy of cs_gi_gather's steps (gather_ray, gather_shade): sharing them moved the full tier's kernel
// (+4-12 % on the 4070); change both

// a gather texel's ray before its trace
struct GatherRay
{
    int2 px;
    float2 uv;
    float3 pos;
    float3 ng;
    float3 dir;
    // 1 / pdf, clamped at grazing angles
    float w;
    // the history's frame count while the view moves (the full-res GI's where the pixel was, 0 off screen), else long
    float age;
}

// false: the sky, its outputs written
bool gather_ray(GiGatherParams p, uint2 gp, out GatherRay r)
{
    r.px = int2(min(gp * p.scale + gather_pick(p.scale, globals.noise_frame), globals.render_size - 1u));
    r.uv = 0.0f;
    r.pos = 0.0f;
    r.ng = 0.0f;
    r.dir = 0.0f;
    r.w = 0.0f;
    r.age = 255.0f;

    const float depth = getTexture(p.depth).Load(int3(r.px, 0)).r;
    if (depth <= 0.0f)
    {
        getStorageImageUint(p.guide) [gp] = guide_pack(0.0f, float3(0.0f, 0.0f, 1.0f));
        write_out(p, gp, 0.0f, 0.0f, -1.0f, TAU_GI_SRC_NONE, 255.0f);
        return false;
    }
    r.uv = (float2(r.px) + 0.5f) * globals.inv_render_size;
    r.pos = world_pos(r.uv, depth);
    const float4 nrm = getStorageImage(p.normal)[r.px];
    const float3 n = oct_decode(nrm.xy);
    r.ng = oct_decode(nrm.zw);
    getStorageImageUint(p.guide) [gp] = guide_pack(depth, r.ng);
    if (p.young != 0u)
    {
        const float2 prev_uv = r.uv + getStorageImage(p.motion)[r.px].xy;
        r.age = 0.0f;
        if (p.prev_gi != TAU_BINDLESS_NONE && all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
        {
            r.age = getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].a;
        }
    }

    const float2 u = screen_noise(gp, NOISE_GATHER);
    r.dir = sample_cosine(n, u);
    // above the geometric surface
    if (dot(r.dir, r.ng) <= 0.0f) { r.dir = reflect(r.dir, r.ng); }
    r.w = PI / max(dot(r.dir, n), TAU_GI_GATHER_MIN_COS);
    return true;
}

// the ray's radiance L from its hit t out (TAU_FOG_FAR: the sky) through the fog to pos: L T + J (1 - T), as if the
// medium along the ray were uniform. J: the source function at the ray's midpoint (at most TAU_FOG_SOURCE_MAX out), so a
// ray crossing the directional light's shafts sees them glow (read at pos itself, the coarse grid's cells straddle the
// surface pos lies on and the ones behind a wall read the probes inside it); off the grid the medium at pos lit like
// this pixel last frame. REGIONS: a region pixel's ray (pos, dir in the view's frame) runs in its world (f): the medium
// there, J from the virtual grid's cells of that world alone (the grid's coarse cells at a far side's point straddle
// the near side's walls)
float3 gather_fog<let REGIONS : bool>(GiGatherParams p, int2 px, float3 pos, float3 dir, float t, float3 L,
                                      RegionFrame f)
{
    FogData* fog = fog_data();
    if (fog == nullptr || (fog.flags & (TAU_FOG_GRID | TAU_FOG_RAYS)) != (TAU_FOG_GRID | TAU_FOG_RAYS)) { return L; }
    bool region = false;
    if (REGIONS) { region = f.region != 0u; }
    const float3 wpos = region ? f.point(pos) : pos;
    const float3 wdir = region ? f.dir(dir) : dir;
    const float T = exp(-fog_optical_depth(fog, wpos, wdir, t));
    if (T >= 1.0f) { return L; }
    const float3 mid = pos + dir * min(0.5f * t, TAU_FOG_SOURCE_MAX);
    float3 J;
    const bool found = region ? virtual_source((FogData*)pc.material_buffer, mid, f.region, J)
                              : froxel_source_current(fog, mid, J);
    if (!found)
    {
        const float3 prev = p.prev_gi != TAU_BINDLESS_NONE ? max(getStorageImage(p.prev_gi)[px].rgb, 0.0f) : 0.0f;
        J = fog_source(fog, wpos, prev, globals.exposure);
    }
    return L * T + J * (1.0f - T);
}

// the ray's radiance (its hit's, else the far field or the sky), through the fog, into the SH pair and its history
// REGIONS: origin and the hit in the world (f carries dir there), the rest in the view's frame (cs_gi_gather's)
void gather_shade<let REGIONS : bool>(GiGatherParams p, uint2 gp, int2 px, float2 uv, float3 pos, float3 ng,
                                      float3 dir, float w, float age, GiData* gi, float to_view, float3 origin,
                                      float resolved, bool found, TraceHit hit, RegionFrame f)
{
    const float3 wdir = REGIONS ? f.dir(dir) : dir;
    const float handoff = max(TAU_GI_HANDOFF_MIN, resolved);
    float3 radiance = 0.0f;
    float hit_t = -1.0f;
    uint src = TAU_GI_SRC_VOLUME;
    bool changed = false;
    // the probes, read once (their volume read inlined once): the far field past the handoff and on a miss, at a hit
    // without a cache cell the light on its surface (emission + albedo x it)
    bool read_probes = true;
    float3 at = origin + wdir * handoff;
    float3 towards = wdir;
    float3 emission = 0.0f;
    float3 albedo = 1.0f;
    if (found && hit.t <= handoff)
    {
        hit_t = hit.t;
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        const float3 hit_pos = origin + wdir * hit.t;
        float3 hit_ng = hit_geo_normal(hit);
        if (dot(hit_ng, wdir) > 0.0f) { hit_ng = -hit_ng; }
        changed = (inst.flags & TAU_INSTANCE_MOVING) != 0u ||
                  (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f);
        if (p.prev_color != TAU_BINDLESS_NONE && hit.t <= TAU_GI_GATHER_SCREEN_MAX &&
            screen_reuse<REGIONS>(p.depth, p.normal, p.motion, p.prev_color, p.albedo, true,
                                  REGIONS ? f.view_point(hit_pos) : hit_pos, REGIONS ? f.view_dir(hit_ng) : hit_ng,
                                  REGIONS ? f.region : 0u, radiance))
        {
            src = TAU_GI_SRC_SCREEN;
            read_probes = false;
        }
        else if (hit_from_outside(hit))
        {
            float3 cached;
            uint slot;
            if (cache_lookup(gi, hit_pos, hit_ng, cached, slot))
            {
                radiance = cached * to_view;
                src = TAU_GI_SRC_CACHE;
                read_probes = false;
            }
            else
            {
                // no probe's ray reached it, so the probes around it may stand behind its wall: read in front of it on
                // the ray; the albedo from a coarse level
                const SurfaceInput s = hit_surface(hit, wdir, false);
                const MaterialSample m = hit_material(hit.instance, s, FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
                emission = m.emission * globals.exposure;
                albedo = m.albedo * (1.0f - m.metallic);
                at = hit_pos - wdir * hit_backoff(resolved, hit.t);
                towards = hit_ng;
            }
        }
        else { read_probes = false; }
    }
    if (read_probes)
    {
        // a hit's fades in (a start, a cut), the far field is black until traced
        radiance = emission + albedo * sample_irradiance_far(gi, at, towards, hit_t >= 0.0f) * to_view;
        if (!found)
        {
            // enclosed, a sky ray is a rare bright spike the far field already holds on average; in the open the far
            // field is about as bright as the sky, which is exact there
            const float ratio =
                luminance(radiance) / max(luminance(sky_irradiance_over_pi(wdir) * globals.exposure), 1e-4f);
            radiance = lerp(radiance, sky_radiance(wdir, TAU_GI_GATHER_SKY_ANGLE) * globals.exposure,
                            smoothstep(TAU_GI_GATHER_SKY_LO, TAU_GI_GATHER_SKY_HI, ratio));
            src = TAU_GI_SRC_SKY;
        }
    }
    // through the fog between here and the hit
    radiance = gather_fog<REGIONS>(p, px, pos, dir, hit_t >= 0.0f ? hit_t : TAU_FOG_FAR, radiance, f);
    const float lum = luminance(radiance);
    if (!all(isfinite(radiance)) || !(lum >= 0.0f)) { radiance = 0.0f; }
    else if (lum > TAU_GI_GATHER_FIREFLY) { radiance *= TAU_GI_GATHER_FIREFLY / lum; }

    float4 sh;
    float2 l1;
    sh_luma_project(dir, radiance, w, sh, l1);
    if (p.prev_sh != TAU_BINDLESS_NONE)
    {
        blend_history<REGIONS>(p, px, uv, pos, ng, changed, REGIONS ? f.region : 0u, sh, l1);
    }
    write_out(p, gp, sh, l1, hit_t, src + (changed ? TAU_GI_SRC_MOVING : 0u), age);
}

// switch: REGIONS the view has regions (regions.h): a region pixel's ray in the world, its hit back in the view's frame
// for the screen, its fog in the world with the virtual grid's source (pc.material_buffer: volumetrics' region_fog);
// its SH and history stay in the view's frame (the G-buffer's)
[shader("compute")]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherParams p = getBufferAs<GiGatherParams>(pc.object_buffer)[0];
    const uint2 gp = tid.xy;
    if (any(gp >= gather_size(p.scale))) { return; }
    const int2 px = int2(min(gp * p.scale + gather_pick(p.scale, globals.noise_frame), globals.render_size - 1u));

    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f)
    {
        getStorageImageUint(p.guide) [gp] = guide_pack(0.0f, float3(0.0f, 0.0f, 1.0f));
        write_out(p, gp, 0.0f, 0.0f, -1.0f, TAU_GI_SRC_NONE, 255.0f);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);
    getStorageImageUint(p.guide) [gp] = guide_pack(depth, ng);
    // the history's frame count while the view moves (the full-res GI's where the pixel was, 0 off screen), else long
    float age = 255.0f;
    if (p.young != 0u)
    {
        const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
        age = 0.0f;
        if (p.prev_gi != TAU_BINDLESS_NONE && all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
        {
            age = getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].a;
        }
    }

    const float2 u = screen_noise(gp, NOISE_GATHER);
    float3 dir = sample_cosine(n, u);
    // above the geometric surface
    if (dot(dir, ng) <= 0.0f) { dir = reflect(dir, ng); }
    // 1 / pdf, clamped at grazing angles
    const float w = PI / max(dot(dir, n), TAU_GI_GATHER_MIN_COS);

    GiData* gi = gi_data();
    // world data and sky into this frame's exposure
    const float to_view = globals.exposure / gi_world_exposure(gi);
    RegionFrame f;
    if (REGIONS) { f = region_frame(px); }
    const float3 wpos = REGIONS ? f.point(pos) : pos;
    const float3 wdir = REGIONS ? f.dir(dir) : dir;
    const float3 origin = offset_ray_origin(wpos, REGIONS ? f.dir(ng) : ng,
                                            drawn_lod(p.clusters, getStorageImageUint(p.vis)[px]));
    const float resolved = probe_handoff(gi, wpos);
    const float handoff = max(TAU_GI_HANDOFF_MIN, resolved);
    float3 radiance = 0.0f;
    float hit_t = -1.0f;
    uint src = TAU_GI_SRC_VOLUME;
    bool changed = false;
    TraceHit hit;
    const bool found = trace_closest(origin, wdir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    // the probes, read once (their volume read inlined once): the far field past the handoff and on a miss, at a hit
    // without a cache cell the light on its surface (emission + albedo x it)
    bool read_probes = true;
    float3 at = origin + wdir * handoff;
    float3 towards = wdir;
    float3 emission = 0.0f;
    float3 albedo = 1.0f;
    if (found && hit.t <= handoff)
    {
        hit_t = hit.t;
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        const float3 hit_pos = origin + wdir * hit.t;
        float3 hit_ng = hit_geo_normal(hit);
        if (dot(hit_ng, wdir) > 0.0f) { hit_ng = -hit_ng; }
        changed = (inst.flags & TAU_INSTANCE_MOVING) != 0u ||
                  (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f);
        if (p.prev_color != TAU_BINDLESS_NONE && hit.t <= TAU_GI_GATHER_SCREEN_MAX &&
            screen_reuse<REGIONS>(p.depth, p.normal, p.motion, p.prev_color, p.albedo, true,
                                  REGIONS ? f.view_point(hit_pos) : hit_pos, REGIONS ? f.view_dir(hit_ng) : hit_ng,
                                  REGIONS ? f.region : 0u, radiance))
        {
            src = TAU_GI_SRC_SCREEN;
            read_probes = false;
        }
        else if (hit_from_outside(hit))
        {
            float3 cached;
            uint slot;
            if (cache_lookup(gi, hit_pos, hit_ng, cached, slot))
            {
                radiance = cached * to_view;
                src = TAU_GI_SRC_CACHE;
                read_probes = false;
            }
            else
            {
                // no probe's ray reached it, so the probes around it may stand behind its wall: read in front of it on
                // the ray; the albedo from a coarse level
                const SurfaceInput s = hit_surface(hit, wdir, false);
                const MaterialSample m = hit_material(hit.instance, s, FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
                emission = m.emission * globals.exposure;
                albedo = m.albedo * (1.0f - m.metallic);
                at = hit_pos - wdir * hit_backoff(resolved, hit.t);
                towards = hit_ng;
            }
        }
        else { read_probes = false; }
    }
    if (read_probes)
    {
        // a hit's fades in (a start, a cut), the far field is black until traced
        radiance = emission + albedo * sample_irradiance_far(gi, at, towards, hit_t >= 0.0f) * to_view;
        if (!found)
        {
            // enclosed, a sky ray is a rare bright spike the far field already holds on average; in the open the far
            // field is about as bright as the sky, which is exact there
            const float ratio =
                luminance(radiance) / max(luminance(sky_irradiance_over_pi(wdir) * globals.exposure), 1e-4f);
            radiance = lerp(radiance, sky_radiance(wdir, TAU_GI_GATHER_SKY_ANGLE) * globals.exposure,
                            smoothstep(TAU_GI_GATHER_SKY_LO, TAU_GI_GATHER_SKY_HI, ratio));
            src = TAU_GI_SRC_SKY;
        }
    }
    // through the fog between here and the hit
    radiance = gather_fog<REGIONS>(p, px, pos, dir, hit_t >= 0.0f ? hit_t : TAU_FOG_FAR, radiance, f);
    const float lum = luminance(radiance);
    if (!all(isfinite(radiance)) || !(lum >= 0.0f)) { radiance = 0.0f; }
    else if (lum > TAU_GI_GATHER_FIREFLY) { radiance *= TAU_GI_GATHER_FIREFLY / lum; }

    float4 sh;
    float2 l1;
    sh_luma_project(dir, radiance, w, sh, l1);
    if (p.prev_sh != TAU_BINDLESS_NONE)
    {
        blend_history<REGIONS>(p, px, uv, pos, ng, changed, REGIONS ? f.region : 0u, sh, l1);
    }
    write_out(p, gp, sh, l1, hit_t, src + (changed ? TAU_GI_SRC_MOVING : 0u), age);
}

// compat (no ray queries): the gather split around its rays, traced bin by bin of their direction (the software walk's
// coherence); records at the split params' rays: per texel origin + bin, dir, hit (t, instance, prim, front | found << 1), bary; then
// the bins' counts, cursors, the total, the order
static const uint GATHER_SKY = 0xFFFFFFFFu;
static const uint GATHER_ORDER = 2u * TAU_GI_GATHER_BINS + 4u;

GiGatherSplitParams split_params() { return getBufferAs<GiGatherSplitParams>(pc.object_buffer)[0]; }
uint4* gather_record(GiGatherSplitParams s, uint i) { return (uint4*)s.rays + i * 4u; }
uint* gather_bins(GiGatherSplitParams s, uint2 gsize) { return (uint*)(s.rays + uint64_t(gsize.x * gsize.y) * 64u); }

// a 16x16 octahedral cell, Morton-ordered
uint gather_dir_bin(float3 d)
{
    const float3 a = d / (abs(d.x) + abs(d.y) + abs(d.z));
    float2 e = a.xy;
    if (a.z < 0.0f) { e = (1.0f - abs(a.yx)) * float2(a.x >= 0.0f ? 1.0f : -1.0f, a.y >= 0.0f ? 1.0f : -1.0f); }
    const uint2 c = min(uint2((e * 0.5f + 0.5f) * 16.0f), uint2(15u));
    uint m = 0u;
    [unroll]
    for (uint b = 0u; b < 4u; ++b) { m |= (((c.x >> b) & 1u) << (2u * b)) | (((c.y >> b) & 1u) << (2u * b + 1u)); }
    return m;
}

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather_rays<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params();
    const GiGatherParams p = s.gather;
    const uint2 gp = tid.xy;
    const uint2 gsize = gather_size(p.scale);
    if (any(gp >= gsize)) { return; }
    uint4* rec = gather_record(s, gp.y * gsize.x + gp.x);
    GatherRay r;
    if (!gather_ray(p, gp, r))
    {
        rec[0] = uint4(0u, 0u, 0u, GATHER_SKY);
        return;
    }
    RegionFrame f;
    if (REGIONS) { f = region_frame(uint2(r.px)); }
    const float3 dir = REGIONS ? f.dir(r.dir) : r.dir;
    const float3 origin = offset_ray_origin(REGIONS ? f.point(r.pos) : r.pos, REGIONS ? f.dir(r.ng) : r.ng,
                                            drawn_lod(p.clusters, getStorageImageUint(p.vis)[r.px]));
    const uint bin = gather_dir_bin(dir);
    rec[0] = uint4(asuint(origin), bin);
    rec[1] = uint4(asuint(dir), 0u);
    InterlockedAdd(gather_bins(s, gsize)[bin], 1u);
}

groupshared uint gs_bin_offset[TAU_GI_GATHER_BINS];

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_BINS, 1, 1)]
void cs_gi_gather_bins(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params();
    const GiGatherParams p = s.gather;
    uint* bins = gather_bins(s, gather_size(p.scale));
    gs_bin_offset[tid.x] = bins[tid.x];
    GroupMemoryBarrierWithGroupSync();
    if (tid.x == 0u)
    {
        uint sum = 0u;
        for (uint b = 0u; b < TAU_GI_GATHER_BINS; ++b)
        {
            const uint c = gs_bin_offset[b];
            gs_bin_offset[b] = sum;
            sum += c;
        }
        bins[2u * TAU_GI_GATHER_BINS] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    bins[TAU_GI_GATHER_BINS + tid.x] = gs_bin_offset[tid.x];
}

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather_order(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params();
    const GiGatherParams p = s.gather;
    const uint2 gp = tid.xy;
    const uint2 gsize = gather_size(p.scale);
    if (any(gp >= gsize)) { return; }
    const uint i = gp.y * gsize.x + gp.x;
    const uint bin = gather_record(s, i)[0].w;
    if (bin == GATHER_SKY) { return; }
    uint* bins = gather_bins(s, gsize);
    uint slot;
    InterlockedAdd(bins[TAU_GI_GATHER_BINS + bin], 1u, slot);
    bins[GATHER_ORDER + slot] = i;
}

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_TRACE_GROUP, 1, 1)]
void cs_gi_gather_trace(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params();
    const GiGatherParams p = s.gather;
    uint* bins = gather_bins(s, gather_size(p.scale));
    if (tid.x >= bins[2u * TAU_GI_GATHER_BINS]) { return; }
    uint4* rec = gather_record(s, bins[GATHER_ORDER + tid.x]);
    TraceHit hit;
    const bool found = trace_closest(asfloat(rec[0].xyz), asfloat(rec[1].xyz), TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    rec[2] = uint4(asuint(hit.t), hit.instance, hit.prim, (hit.front_face ? 1u : 0u) | (found ? 2u : 0u));
    rec[3] = uint4(asuint(hit.bary), 0u, 0u);
}

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather_shade<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params();
    const GiGatherParams p = s.gather;
    const uint2 gp = tid.xy;
    const uint2 gsize = gather_size(p.scale);
    if (any(gp >= gsize)) { return; }
    uint4* rec = gather_record(s, gp.y * gsize.x + gp.x);
    if (rec[0].w == GATHER_SKY) { return; }
    // the same ray again (its guide written alike)
    GatherRay r;
    gather_ray(p, gp, r);
    GiData* gi = gi_data();
    const float to_view = globals.exposure / gi_world_exposure(gi);
    const float3 origin = asfloat(rec[0].xyz);
    RegionFrame f;
    if (REGIONS) { f = region_frame(uint2(r.px)); }
    const float resolved = probe_handoff(gi, REGIONS ? f.point(r.pos) : r.pos);
    const uint4 h = rec[2];
    TraceHit hit;
    hit.t = asfloat(h.x);
    hit.instance = h.y;
    hit.prim = h.z;
    hit.bary = asfloat(rec[3].xy);
    hit.front_face = (h.w & 1u) != 0u;
    gather_shade<REGIONS>(p, gp, r.px, r.uv, r.pos, r.ng, r.dir, r.w, r.age, gi, to_view, origin, resolved,
                          (h.w & 2u) != 0u, hit, f);
}

// GI only: the full-res GI x the directional occlusion's diffuse factor, GI gather: the raw gather's nearest texel,
// both as E / pi on a white surface (pre-exposed, the sky where nothing is drawn); as display colours the gather's
// source (sky blue, screen green, cache yellow, far field / fallback / inside geometry red, nothing black) and the
// directional occlusion's visibility (white: open, also without it)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_screen_view(uint3 tid: SV_DispatchThreadID)
{
    const GiScreenViewParams p = getBufferAs<GiScreenViewParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> color = getStorageImage(p.color);
    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    const uint2 gp = gather_texel(tid.xy, p.scale);
    if (p.view == TAU_DEBUG_VIEW_GI_GATHER_SOURCE)
    {
        const uint src = aux_src(getStorageImageUint(p.aux)[gp]) & TAU_GI_SRC_MASK;
        float3 c = 0.0f;
        if (src == TAU_GI_SRC_SKY) { c = float3(0.3f, 0.6f, 1.0f); }
        else if (src == TAU_GI_SRC_SCREEN) { c = float3(0.2f, 0.9f, 0.2f); }
        else if (src == TAU_GI_SRC_CACHE) { c = float3(1.0f, 0.85f, 0.1f); }
        else if (src == TAU_GI_SRC_VOLUME) { c = float3(0.95f, 0.2f, 0.15f); }
        color[tid.xy] = float4(c, 1.0f);
        return;
    }
    float vis = 1.0f;
    if (d > 0.0f && p.occlusion != TAU_BINDLESS_NONE)
    {
        const float3 ng = oct_decode(getStorageImage(p.normal)[tid.xy].zw);
        vis = occlusion_at<false>(p.occlusion, p.occlusion_guide, p.occlusion_scale, tid.xy, d, ng);
    }
    if (p.view == TAU_DEBUG_VIEW_GI_OCCLUSION)
    {
        color[tid.xy] = float4(vis.xxx, 1.0f);
        return;
    }
    if (d <= 0.0f)
    {
        color[tid.xy] = float4(sky_background(tid.xy) * globals.exposure, 1.0f);
        return;
    }
    if (p.view == TAU_DEBUG_VIEW_GI_ONLY)
    {
        color[tid.xy] = float4(getStorageImage(p.gi)[tid.xy].rgb * occlusion_diffuse(vis), 1.0f);
        return;
    }
    const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy);
    color[tid.xy] = float4(gather_irradiance(p.sh, p.l1, gp, n), 1.0f);
}
