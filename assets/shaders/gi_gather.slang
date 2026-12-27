// the screen GI's gather (gi_screen.h): one cosine ray per gather texel, from this frame's pick in its block. The hit's
// radiance, in order: last frame's lit image where the hit is the visible surface there (up to SCREEN_MAX m), the
// radiance cache (hits from outside, lookup only), the hit's material at a coarse texture level x the probes just in
// front of it (a hit from outside the cache misses; inside geometry stays black); a miss the sky. As E / pi and
// its slope (GatherTexel) blended into last frame's denoised gather, pre-exposed. The views read the raw gather's
// nearest texel at each pixel, or the full-res GI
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
import tau_sway_rays;
import tau_trace;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(GiGatherParams, params);
TAU_PARAMS(GiScreenViewParams, view_params);

// last frame's denoised texels
struct GatherHistory
{
    float4 e;
    float2 g;
    // their accepted weight
    float w;
    // the frames of history behind the surface (the full-res GI's count where it was), 0: it was off screen or behind
    // something
    float age;
    bool mover;
    uint2 light; // GiLight, 0: none
}

// last frame's denoised texels around pixel px (bilinear over the blocks' centres), those of its surface. REGIONS:
// texels of the pixel's region (region) only
GatherHistory gather_history<let REGIONS : bool>(GiGatherParams p, int2 px, float2 motion, GiHistory last, float3 ng,
                                                 uint region)
{
    // a texel stands for its block: a still camera reads its own texel (by the picks, a half-texel step a frame spread
    // it over its neighbours, metres from afar)
    const float2 centre = (float2(px / int(p.scale) * int(p.scale)) + 0.5f * float(p.scale)) * globals.inv_render_size;
    const float2 pp = history_snap((history_pixel(centre, motion) - (0.5f * float(p.scale) - 0.5f)) / float(p.scale));
    // last frame's texel q held its pick then
    const uint2 pick = gather_pick(p.scale, globals.noise_frame - 1u);
    const uint prev_region = REGIONS ? region_prev_id(region) : 0u;
    const int2 size = int2(gather_size(p.scale));
    const int2 p0 = int2(floor(pp));
    const float2 fr = pp - float2(p0);
    GatherHistory r = { 0.0f, 0.0f, 0.0f, 0.0f, last.mover, 0u };
    // sums by w: the mean, the variance, the block's mean; the frames
    float3 light = 0.0f;
    float2 frames = 0.0f;
    for (uint i = 0; i < 4; ++i)
    {
        const int2 q = p0 + int2(i & 1u, i >> 1u);
        const float w = bilinear_weight(i, fr);
        if (w <= 0.0f || any(q < 0) || any(q >= size)) { continue; }
        if (REGIONS && prev_pixel_region(min(uint2(q) * p.scale + pick, globals.render_size - 1u)) != prev_region)
        {
            continue;
        }
        const uint4 v = getStorageImageUint4(p.prev_gather)[q];
        if (!history_accept(guide_depth(v.w), guide_normal(v.w), last.expect, last.tol, ng, 0.8f)) { continue; }
        const GiLight l = gi_light_unpack(getStorageImageUint4(p.prev_light)[q].xy);
        r.e += gather_e(v) * w;
        r.g += gather_g(v) * w;
        light += float3(l.mean, l.dev * l.dev, l.block) * w;
        frames += float2(l.frames, l.block_frames) * w;
        r.w += w;
    }
    if (r.w <= 1e-3f || last.mover) { return r; }
    light /= r.w;
    frames = floor(frames / r.w + 0.5f);
    // the mean spreads slowly over its surface: a different neighbour every frame
    const uint turn = globals.noise_frame % 4u;
    const int2 q = int2(round(pp)) + ((turn & 1u) == 0u ? int2(1, 0) : int2(0, 1)) * (turn < 2u ? 1 : -1);
    if (frames.x > 0.0f && all(q >= 0) && all(q < size) &&
        (!REGIONS || prev_pixel_region(min(uint2(q) * p.scale + pick, globals.render_size - 1u)) == prev_region))
    {
        const GiLight l = gi_light_unpack(getStorageImageUint4(p.prev_light)[q].xy);
        const uint guide = getStorageImageUint4(p.prev_gather)[q].w;
        if (l.frames > 0.0f &&
            history_accept(guide_depth(guide), guide_normal(guide), last.expect, last.tol, ng, 0.8f))
        {
            light.xy = lerp(light.xy, float2(l.mean, l.dev * l.dev), TAU_GI_LIGHT_SPREAD);
        }
    }
    const float scale = history_scale();
    const GiLight l = { light.x * scale, sqrt(light.y) * scale, light.z * scale, min(frames.x, p.light_max), frames.y };
    r.light = gi_light_pack(l);
    return r;
}

// the history of the surface at pixel px (pos, ng)
GatherHistory history_at<let REGIONS : bool>(GiGatherParams p, int2 px, float2 uv, float3 pos, float3 ng)
{
    const float2 motion = getStorageImage(p.motion)[px].xy;
    const float2 prev_uv = uv + motion;
    if (p.prev_gather == TAU_BINDLESS_NONE || any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f))
    {
        const GatherHistory none = { 0.0f, 0.0f, 0.0f, 0.0f, false, 0u };
        return none;
    }
    GatherHistory r = gather_history<REGIONS>(p, px, motion, gi_history(pos, motion), ng,
                                              REGIONS ? pixel_region(uint2(px)) : 0u);
    if (r.w > 1e-3f) { r.age = getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].a; }
    return r;
}

// a ray's luminance at most: its share of the history is 1 / (1 + age), so it moves the mean by p.limit on a fresh
// texel, by more the longer the history (a bright ray is sparkle on the first, light on the second). None on movers:
// their history stays short, the light a limit takes there never comes back
float ray_limit(GiGatherParams p, GatherHistory h)
{
    if (p.limit <= 0.0f || h.mover) { return TAU_GI_RADIANCE_MAX; }
    return min(p.limit * globals.exposure * (1.0f + h.age) * (1.0f + h.age / TAU_GI_GATHER_LIMIT_AGE),
               TAU_GI_RADIANCE_MAX);
}

// h under this frame's ray at 1 / (n + 1): n its age and the prior's frames (cs_gi_gather_prior), capped at n_max
// (n_dyn on a mover or for a ray that saw one). The denoise filters the blend into the next frame's history: a
// recursive filter
void blend_history(GiGatherParams p, GatherHistory h, bool dyn_ray, inout float4 e, inout float2 g)
{
    if (h.w <= 1e-3f) { return; }
    const float n_cap = h.mover || dyn_ray ? min(p.n_dyn, p.n_max) : p.n_max;
    const float w_cur = 1.0f / (clamp(h.age + p.prior, 0.0f, n_cap - 1.0f) + 1.0f);
    // last frame's exposure into this one's
    const float rescale = history_scale() / h.w;
    // one bad texel never spreads through the history
    const float4 be = lerp(h.e * rescale, e, w_cur);
    const float2 bg = lerp(h.g * rescale, g, w_cur);
    if (all(isfinite(be))) { e = be; }
    if (all(isfinite(bg))) { g = bg; }
}

// lum: this frame's ray. It enters the mean with its whole block: a weight that knew the blurred rays' luck would
// darken the picture
void write_light(GiGatherParams p, uint2 gp, GatherHistory h, bool dyn_ray, float lum)
{
    GiLight l = { 0.0f, 0.0f, lum, 0.0f, 1.0f };
    const uint3 nz = store_noise(uint3(gp, 1u), NOISE_ROUND_GI_GATHER);
    if (h.light.y != 0u)
    {
        l = gi_light_unpack(h.light);
        if (dyn_ray) { l.frames = min(l.frames, TAU_GI_LIGHT_MOVING_FRAMES); }
        l.block_frames += 1.0f;
        l.block = lerp(l.block, lum, 1.0f / l.block_frames);
        // staggered over the texels
        if (l.block_frames >= float(TAU_GI_LIGHT_BLOCK + (nz.z & 15u)))
        {
            const float all_frames = l.frames + l.block_frames;
            const float n = min(all_frames, max(p.light_max, l.block_frames));
            const float share = l.block_frames / min(all_frames, max(p.light_weight, l.block_frames));
            const float d = l.block - l.mean;
            // a ray's variance as the block's distance from the mean shows it; a first block shows none
            const float var = l.frames > 0.0f ? lerp(l.dev * l.dev, d * d * l.block_frames * l.frames / all_frames,
                                                     max(share, 0.2f))
                                              : TAU_GI_LIGHT_FIRST_VAR * l.block * l.block;
            l = { l.mean + d * share, sqrt(var), 0.0f, n, 0.0f };
        }
    }
    const float3 m = round_half_stochastic(float3(l.mean, l.dev, l.block), noise_bytes(nz.x).xyz);
    l.mean = m.x;
    l.dev = m.y;
    l.block = m.z;
    getStorageImageUint4(p.light)[gp] = uint4(gi_light_pack(l), 0u, 0u);
}

void write_out(GiGatherParams p, uint2 gp, uint guide, float4 e, float2 g, float hit_t, uint src, float age)
{
    // rounded stochastically: the history's small blends survive the half floats
    const uint3 nz = store_noise(uint3(gp, 0u), NOISE_ROUND_GI_GATHER);
    const GatherTexel t = { round_half_stochastic(e, noise_bytes(nz.x)),
                            round_half_stochastic(g, noise_bytes(nz.y).xy), guide };
    getStorageImageUint4(p.gather)[gp] = gather_pack(t);
    getStorageImageUint(p.aux) [gp] = aux_pack(hit_t, src, age);
}

// a gather texel's ray before its trace, in the view's frame
struct GatherRay
{
    int2 px;
    float depth;
    float3 pos;
    float3 n;
    float3 ng;
    float3 dir;
    GatherHistory history;
    // guide_pack
    uint guide;
}

// the ray alone, its history empty; false: none (the sky)
bool texel_ray(GiGatherParams p, uint2 gp, out GatherRay r)
{
    r.px = int2(min(gp * p.scale + gather_pick(p.scale, globals.noise_frame), globals.render_size - 1u));
    r.depth = getTexture(p.depth).Load(int3(r.px, 0)).r;
    r.pos = 0.0f;
    r.n = 0.0f;
    r.ng = 0.0f;
    r.dir = 0.0f;
    r.history = { 0.0f, 0.0f, 0.0f, 0.0f, false, 0u };
    r.guide = 0u;

    if (r.depth <= 0.0f) { return false; }
    const float2 uv = (float2(r.px) + 0.5f) * globals.inv_render_size;
    r.pos = world_pos(uv, r.depth);
    const float4 nrm = getStorageImage(p.normal)[r.px];
    r.n = oct_decode(nrm.xy);
    r.ng = oct_decode(nrm.zw);
    r.guide = guide_pack(r.depth, r.ng);

    r.dir = sample_cosine(r.n, screen_noise(gp, NOISE_GATHER));
    // above the geometric surface
    if (dot(r.dir, r.ng) <= 0.0f) { r.dir = reflect(r.dir, r.ng); }
    return true;
}

// where the ray starts in the world, off the drawn level; f: a region pixel's far side
float3 world_origin<let REGIONS : bool, let SWAYS : bool>(GiGatherParams p, GatherRay r, RegionFrame f)
{
    return drawn_ray_origin<SWAYS>(REGIONS ? f.point(r.pos) : r.pos, REGIONS ? f.dir(r.ng) : r.ng,
                                   drawn_lod(p.clusters, getStorageImageUint(p.vis)[r.px]));
}

// false: no ray (the sky), its outputs written
bool gather_ray<let REGIONS : bool>(GiGatherParams p, uint2 gp, out GatherRay r)
{
    if (!texel_ray(p, gp, r))
    {
        getStorageImageUint4(p.light)[gp] = 0u;
        write_out(p, gp, guide_pack(0.0f, float3(0.0f, 0.0f, 1.0f)), 0.0f, 0.0f, -1.0f, TAU_GI_SRC_NONE, 255.0f);
        return false;
    }
    r.history = history_at<REGIONS>(p, r.px, (float2(r.px) + 0.5f) * globals.inv_render_size, r.pos, r.ng);
    return true;
}

// the ray's radiance L from its hit t out (TAU_FOG_FAR: the sky) through the fog to pos: L T + J (1 - T). J: the source
// function at a random point of the medium along the ray (fog_ray), so rays
// crossing the directional light's shafts see them glow; off the grid the medium there lit by the directional light and
// like this pixel last frame. REGIONS: a region pixel's ray (pos, dir in the view's frame) runs in its world (f): the
// medium there, J from the virtual grid's cells of that world alone (the grid's coarse cells at a far side's point
// straddle the near side's walls)
float3 gather_fog<let REGIONS : bool>(GiGatherParams p, int2 px, float3 pos, float3 dir, float t, float3 L,
                                      RegionFrame f)
{
    FogData* fog = fog_data();
    if (fog == nullptr || (fog.flags & TAU_FOG_RAYS) == 0u) { return L; }
    bool region = false;
    if (REGIONS) { region = f.region != 0u; }
    const float3 wpos = region ? f.point(pos) : pos;
    const float3 wdir = region ? f.dir(dir) : dir;
    FogPoint at;
    const float T = exp(-fog_ray(fog, wpos, wdir, t, unorm32(pcg3d(uint3(uint2(px), globals.noise_frame)).x), at));
    if (T >= 1.0f) { return L; }
    float3 J;
    const bool found = region ? virtual_source((FogData*)pc.material_buffer, pos + dir * at.s, f.region, J)
                              : froxel_source_current(fog, pos + dir * at.s, J);
    if (!found)
    {
        const float3 prev = p.prev_gi != TAU_BINDLESS_NONE ? max(getStorageImage(p.prev_gi)[px].rgb, 0.0f) : 0.0f;
        J = fog_source(fog, at, wpos + wdir * at.s, wdir, prev * history_scale(), globals.exposure);
    }
    J += fog_dir_source(fog, at, wpos + wdir * at.s, wdir) * globals.exposure;
    return L * T + J * (1.0f - T);
}

// a ray's light without the pixel's directional occlusion: the lighting multiplies by the same factor after the blur
// (occlusion_factor)
float3 unoccluded<let REGIONS : bool>(GiGatherParams p, int2 px, float depth, float3 ng, float3 radiance)
{
    if (p.occlusion == TAU_BINDLESS_NONE) { return radiance; }
    return radiance / occlusion_factor(occlusion_at<REGIONS>(p.occlusion, p.occlusion_guide, p.occlusion_scale,
                                                             uint2(px), depth, ng));
}

// one ray's shading, into the texel and its history: its hit's radiance, else the sky's, through the fog. REGIONS:
// origin and the hit in the world (f carries the ray there), the rest in the view's frame
void gather_shade<let REGIONS : bool>(GiGatherParams p, uint2 gp, GatherRay r, GiData* gi, float3 origin, bool found,
                                      TraceHit hit, RegionFrame f)
{
    // world data and sky into this frame's exposure
    const float to_view = globals.exposure / gi_world_exposure(gi);
    const float3 wdir = REGIONS ? f.dir(r.dir) : r.dir;
    float3 radiance = 0.0f;
    float hit_t = -1.0f;
    uint src = TAU_GI_SRC_INSIDE;
    bool changed = false;
    if (found)
    {
        hit_t = hit.t;
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        const float3 hit_pos = origin + wdir * hit.t;
        const float3 hit_ng = hit_facing_normal(hit, wdir);
        changed = (inst.flags & TAU_INSTANCE_MOVING) != 0u ||
                  (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f);
        if (p.prev_color != TAU_BINDLESS_NONE && hit.t <= TAU_GI_GATHER_SCREEN_MAX &&
            screen_reuse<REGIONS>(p.depth, p.normal, p.motion, p.prev_color, p.albedo, true,
                                  REGIONS ? f.view_point(hit_pos) : hit_pos, REGIONS ? f.view_dir(hit_ng) : hit_ng,
                                  REGIONS ? f.region : 0u, radiance))
        {
            src = TAU_GI_SRC_SCREEN;
        }
        else if (hit_from_outside(hit))
        {
            float3 cached;
            uint age;
            if (cache_lookup(gi, hit_pos, hit_ng, cached, age))
            {
                radiance = cached * to_view;
                src = age > gi.wanted_age ? TAU_GI_SRC_OLD : TAU_GI_SRC_CACHE;
            }
            else
            {
                src = TAU_GI_SRC_VOLUME;
                radiance =
                    uncached_hit(gi, hit, origin, wdir, hit_ng, REGIONS ? f.dir(r.ng) : r.ng, true) * to_view;
            }
        }
    }
    else
    {
        radiance = sky_radiance(wdir, TAU_GI_GATHER_SKY_ANGLE) * globals.exposure;
        src = TAU_GI_SRC_SKY;
    }
    // through the fog between here and the hit
    radiance = gather_fog<REGIONS>(p, r.px, r.pos, r.dir, hit_t >= 0.0f ? hit_t : TAU_FOG_FAR, radiance, f);
    radiance = unoccluded<REGIONS>(p, r.px, r.depth, r.ng, radiance);
    float lum = luminance(radiance);
    if (!all(isfinite(radiance)) || !(lum >= 0.0f))
    {
        radiance = 0.0f;
        lum = 0.0f;
    }
    const float limit = ray_limit(p, r.history);
    if (lum > limit) { radiance *= limit / lum; }

    float4 e;
    float2 g;
    write_light(p, gp, r.history, changed, min(lum, limit));
    gather_project(r.dir, r.n, radiance, e, g);
    blend_history(p, r.history, changed, e, g);
    write_out(p, gp, r.guide, e, g, hit_t, src + (changed ? TAU_GI_SRC_MOVING : 0u), r.history.age);
}

// switch: REGIONS the view has regions (regions.h): a region pixel's ray in the world, its hit back in the view's frame
// for the screen, its fog in the world with the virtual grid's source (pc.material_buffer: volumetrics' region_fog);
// its texel and history stay in the view's frame (the G-buffer's). SWAYS: the world has plants (sway_t)
[shader("compute")]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather<let REGIONS : bool, let SWAYS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherParams p = params;
    const uint2 gp = tid.xy;
    if (any(gp >= gather_size(p.scale))) { return; }
    GatherRay r;
    if (!gather_ray<REGIONS>(p, gp, r)) { return; }
    GiData* gi = gi_data();
    RegionFrame f;
    if (REGIONS) { f = region_frame(uint2(r.px)); }
    const float3 origin = world_origin<REGIONS, SWAYS>(p, r, f);
    TraceHit hit;
    const bool found =
        trace_closest(origin, REGIONS ? f.dir(r.dir) : r.dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    gather_shade<REGIONS>(p, gp, r, gi, origin, found, hit, f);
}

// a thread per WANTED_TILE^2 texels, the main view's: one of their rays whose cell was missing, else old, for the world
// side to trace again next frame (gi_probes.slang cs_gi_wanted_trace). No probe's ray may ever reach those cells
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_gather_wanted<let REGIONS : bool, let SWAYS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherParams p = params;
    GiData* gi = gi_data();
    const uint2 size = gather_size(p.scale);
    const uint2 tiles = (size + TAU_GI_WANTED_TILE - 1u) / TAU_GI_WANTED_TILE;
    const uint n = tid.y * tiles.x + tid.x;
    if (any(tid.xy >= tiles) || n >= gi.wanted_count) { return; }

    // a random quarter of the texels
    const uint TEXELS = TAU_GI_WANTED_TILE * TAU_GI_WANTED_TILE;
    const uint first = pcg3d(uint3(tid.xy, globals.noise_frame)).x;
    uint2 pick = ~0u;
    for (uint i = 0u; i < TEXELS / 4u; ++i)
    {
        const uint k = (first + i * 27u) % TEXELS;
        const uint2 gp = tid.xy * TAU_GI_WANTED_TILE + uint2(k % TAU_GI_WANTED_TILE, k / TAU_GI_WANTED_TILE);
        if (any(gp >= size)) { continue; }
        const uint src = aux_src(getStorageImageUint(p.aux)[gp]) & TAU_GI_SRC_MASK;
        if (src == TAU_GI_SRC_VOLUME)
        {
            pick = gp;
            break;
        }
        if (src == TAU_GI_SRC_OLD && pick.x == ~0u) { pick = gp; }
    }

    uint4 ray = 0u;
    GatherRay r;
    if (pick.x != ~0u && texel_ray(p, pick, r))
    {
        RegionFrame f;
        if (REGIONS) { f = region_frame(uint2(r.px)); }
        ray = uint4(asuint(world_origin<REGIONS, SWAYS>(p, r, f)), wanted_pack_dir(REGIONS ? f.dir(r.dir) : r.dir));
    }
    ((uint4*)gi.wanted)[n] = ray;
}

// while the view moves: the texels without history start from the probes' light, worth p.prior frames (the rays of a
// surface just come into view are few; a limit tight enough to hide that darkened fast turns)
[shader("compute")]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather_prior<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherParams p = params;
    const uint2 gp = tid.xy;
    if (any(gp >= gather_size(p.scale))) { return; }
    const uint aux = getStorageImageUint(p.aux)[gp];
    if (aux_age(aux) > 0.0f || aux_src(aux) == TAU_GI_SRC_NONE) { return; }
    const int2 px = int2(min(gp * p.scale + gather_pick(p.scale, globals.noise_frame), globals.render_size - 1u));
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float3 pos = world_pos((float2(px) + 0.5f) * globals.inv_render_size, depth);
    float3 at = pos;
    float3 ng = oct_decode(getStorageImage(p.normal)[px].zw);
    float3 v = normalize(globals.camera_pos.xyz - pos);
    if (REGIONS)
    {
        const RegionFrame f = region_frame(px);
        at = f.point(pos);
        ng = f.dir(ng);
        v = f.dir(v);
    }
    GiData* gi = gi_data();
    const uint3 nz = store_noise(uint3(gp, 2u), NOISE_ROUND_GI_GATHER);
    // the soft visibility is calm but lets light through thin walls, the hard one does not but flips from frame to
    // frame: the soft one's light, not much more than the hard one's
    float3 prior = sample_irradiance(gi, at, ng, v);
    const float most = 1.25f * luminance(sample_irradiance_off(gi, at, ng, ng, noise_bytes(nz.z).x));
    prior *= min(1.0f, most / max(luminance(prior), 1e-9f)) * (globals.exposure / gi_world_exposure(gi));
    if (!all(isfinite(prior))) { return; }
    const uint4 texel = getStorageImageUint4(p.gather)[gp];
    const float w = 1.0f / (p.prior + 1.0f);
    const GatherTexel t = { round_half_stochastic(lerp(float4(prior, 0.0f), gather_e(texel), w), noise_bytes(nz.x)),
                            round_half_stochastic(gather_g(texel) * w, noise_bytes(nz.y).xy), texel.w };
    getStorageImageUint4(p.gather)[gp] = gather_pack(t);
}

// compat (no ray queries): the gather split around its rays, traced bin by bin of their direction (the software walk's
// coherence); records at the split params' rays: per texel origin + bin, dir, hit (t, instance, prim,
// front | found << 1), bary; then the bins' counts, cursors, the total, the order
static const uint GATHER_SKY = 0xFFFFFFFFu;
static const uint GATHER_ORDER = 2u * TAU_GI_GATHER_BINS + 4u;

TAU_PARAMS(GiGatherSplitParams, split_params);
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
void cs_gi_gather_rays<let REGIONS : bool, let SWAYS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params;
    const GiGatherParams p = s.gather;
    const uint2 gp = tid.xy;
    const uint2 gsize = gather_size(p.scale);
    if (any(gp >= gsize)) { return; }
    uint4* rec = gather_record(s, gp.y * gsize.x + gp.x);
    GatherRay r;
    if (!gather_ray<REGIONS>(p, gp, r))
    {
        rec[0] = uint4(0u, 0u, 0u, GATHER_SKY);
        return;
    }
    RegionFrame f;
    if (REGIONS) { f = region_frame(uint2(r.px)); }
    const float3 dir = REGIONS ? f.dir(r.dir) : r.dir;
    const float3 origin = world_origin<REGIONS, SWAYS>(p, r, f);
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
    const GiGatherSplitParams s = split_params;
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
    const GiGatherSplitParams s = split_params;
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
    const GiGatherSplitParams s = split_params;
    const GiGatherParams p = s.gather;
    uint* bins = gather_bins(s, gather_size(p.scale));
    if (tid.x >= bins[2u * TAU_GI_GATHER_BINS]) { return; }
    uint4* rec = gather_record(s, bins[GATHER_ORDER + tid.x]);
    TraceHit hit;
    const bool found =
        trace_closest(asfloat(rec[0].xyz), asfloat(rec[1].xyz), TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    rec[2] = uint4(asuint(hit.t), hit.instance, hit.prim, (hit.front_face ? 1u : 0u) | (found ? 2u : 0u));
    rec[3] = uint4(asuint(hit.bary), 0u, 0u);
}

[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather_shade<let REGIONS : bool, let SWAYS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiGatherSplitParams s = split_params;
    const GiGatherParams p = s.gather;
    const uint2 gp = tid.xy;
    const uint2 gsize = gather_size(p.scale);
    if (any(gp >= gsize)) { return; }
    uint4* rec = gather_record(s, gp.y * gsize.x + gp.x);
    if (rec[0].w == GATHER_SKY) { return; }
    // the same ray again
    GatherRay r;
    gather_ray<REGIONS>(p, gp, r);
    const float3 origin = asfloat(rec[0].xyz);
    RegionFrame f;
    if (REGIONS) { f = region_frame(uint2(r.px)); }
    const uint4 h = rec[2];
    TraceHit hit;
    hit.t = asfloat(h.x);
    hit.instance = h.y;
    hit.prim = h.z;
    hit.bary = asfloat(rec[3].xy);
    hit.front_face = (h.w & 1u) != 0u;
    gather_shade<REGIONS>(p, gp, r, gi_data(), origin, (h.w & 2u) != 0u, hit, f);
}

// GI only: the full-res GI x the directional occlusion's diffuse factor, GI gather: the raw gather's nearest texel,
// both as E / pi on a white surface (pre-exposed, the sky where nothing is drawn); as display colours the gather's
// source (sky blue, screen green, cache yellow, an old cell orange, no cell red, inside geometry magenta, nothing
// black) and the directional occlusion's visibility (white: open, also without it)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_screen_view(uint3 tid: SV_DispatchThreadID)
{
    const GiScreenViewParams p = view_params;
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
        else if (src == TAU_GI_SRC_OLD) { c = float3(1.0f, 0.45f, 0.0f); }
        else if (src == TAU_GI_SRC_VOLUME) { c = float3(0.95f, 0.1f, 0.1f); }
        else if (src == TAU_GI_SRC_INSIDE) { c = float3(0.6f, 0.0f, 0.6f); }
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
        color[tid.xy] = float4(getStorageImage(p.gi)[tid.xy].rgb * occlusion_factor(vis), 1.0f);
        return;
    }
    const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy);
    color[tid.xy] = float4(gather_irradiance(p.gather, gp, n), 1.0f);
}
