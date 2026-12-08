// the screen GI's gather (gi_screen.h): one cosine ray per gather texel, from this frame's pick in its block. The hit's
// radiance, in order: last frame's lit image where the hit is the visible surface there (up to SCREEN_MAX m), the
// radiance cache (hits from outside, lookup only), the hit's material at a coarse texture level x the probes (a hit
// from outside the cache misses; inside geometry stays black); past RAY_MAX m the far field there, a miss that far
// field blended into the sky. Projected into the luma SH pair and blended into last frame's denoised pair, pre-exposed. The views read the
// raw gather's nearest texel at each pixel, or the full-res GI
import tau_classes;
import tau_fog;
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_sampling;
import tau_sky;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// the hit is the visible surface at its pixel (depth within 2 %: reverse depth is ~1 / linear depth; the facing
// geometric normals agree, or a surface just behind the visible one passes): last frame's lit image there, through the
// motion vectors. A light-backed decal's glow is skipped (its light reaches the scene through the area light; the
// cache, which leaves that emission out, answers)
bool screen_lookup(GiGatherParams p, float3 hit_pos, float3 hit_ng, out float3 radiance)
{
    radiance = 0.0f;
    const float4 clip = mul(globals.view_proj, float4(hit_pos, 1.0f));
    if (clip.w <= 1e-4f) { return false; }
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5f + 0.5f;
    if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return false; }
    const int2 px = int2(uv * float2(globals.render_size));
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f || abs(depth - ndc.z) > 0.02f * ndc.z) { return false; }
    if (dot(oct_decode(getStorageImage(p.normal)[px].zw), hit_ng) < 0.9f) { return false; }
    if (albedo_glow(getTexture(p.albedo).Load(int3(px, 0)).a)) { return false; }
    const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
    if (any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return false; }
    const float4 c = getTexture(p.prev_color).Load(int3(int2(prev_uv * float2(globals.render_size)), 0));
    radiance = c.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f));
    return all(c == c);
}

// last frame's denoised pair, reprojected (bilinear over last frame's picks, each texel tested against its guide),
// under this frame's ray at 1 / (n + 1): n the full-res GI's frame count there, capped at n_max (n_dyn on a mover or
// for a ray that saw one). The denoise filters the blend into the next frame's history: a recursive filter
void blend_history(GiGatherParams p, int2 px, float2 uv, float3 pos, float3 ng, bool dyn_ray, inout float4 sh,
                   inout float2 l1)
{
    const float2 motion = getStorageImage(p.motion)[px].xy;
    const float2 prev_uv = uv + motion;
    // where this surface was in last frame's depth (if it stood still)
    const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    const float expect = pclip.z / pclip.w;
    const bool mover = gi_on_mover(pos, pclip, motion);
    const float tol = mover ? 0.1f : 0.03f;
    // last frame's texels hold its picks
    const float2 pixel = history_pixel(uv, motion);
    const float2 pp = (pixel - float2(gather_pick(p.scale, p.prev_noise_frame))) / float(p.scale);
    const int2 p0 = int2(floor(pp));
    const float2 fr = pp - float2(p0);
    const int2 gsize = int2(gather_size(p.scale));
    float4 hs = 0.0f;
    float2 hl = 0.0f;
    float hw = 0.0f;
    for (uint i = 0; i < 4; ++i)
    {
        const int2 q = p0 + int2(i & 1u, i >> 1u);
        if (any(q < 0) || any(q >= gsize)) { continue; }
        const uint g = getStorageImageUint(p.prev_guide)[q];
        if (!gi_history_match(guide_depth(g), guide_normal(g), expect, tol, ng)) { continue; }
        const float w = bilinear_weight(i, fr);
        hs += getStorageImage(p.prev_sh)[q] * w;
        hl += getStorageImage(p.prev_l1)[q].xy * w;
        hw += w;
    }
    if (hw <= 1e-3f || any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return; }
    const float n_cap = mover || dyn_ray ? min(p.n_dyn, p.n_max) : p.n_max;
    const float n_full = getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].a;
    const float w_cur = 1.0f / (clamp(n_full, 0.0f, n_cap - 1.0f) + 1.0f);
    // last frame's exposure into this one's
    const float rescale = globals.exposure / max(globals.prev_exposure, 1e-30f);
    // one bad texel never spreads through the history
    const float4 bs = lerp(hs / hw * rescale, sh, w_cur);
    const float2 bl = lerp(hl / hw * rescale, l1, w_cur);
    if (all(isfinite(bs))) { sh = bs; }
    if (all(isfinite(bl))) { l1 = bl; }
}

void write_out(GiGatherParams p, uint2 gp, float4 sh, float2 l1, float hit_t, uint src, float age)
{
    getStorageImage(p.sh)[gp] = sh;
    getStorageImage(p.l1) [gp] = float4(l1, 0.0f, 0.0f);
    getStorageImageUint(p.aux) [gp] = aux_pack(hit_t, src, age);
}

[shader("compute")]
[numthreads(TAU_GI_GATHER_GROUP, TAU_GI_GATHER_GROUP, 1)]
void cs_gi_gather(uint3 tid: SV_DispatchThreadID)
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
    const float4 w4 = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    const float3 pos = globals.camera_pos.xyz + w4.xyz / w4.w;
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
        if (p.prev_gi != 0u && all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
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
    const float3 origin = offset_ray_origin(pos, ng, drawn_lod(p.clusters, getStorageImageUint(p.vis)[px]));
    const float3 far_at = origin + dir * TAU_GI_GATHER_RAY_MAX;
    float3 radiance = 0.0f;
    float hit_t = -1.0f;
    uint src = TAU_GI_SRC_VOLUME;
    bool changed = false;
    TraceHit hit;
    if (!trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit))
    {
        // enclosed, a sky ray is a rare bright spike the far field already holds on average; in the open the far
        // field is about as bright as the sky, which is exact there
        const float3 far = sample_irradiance_far(gi, far_at, dir) * to_view;
        const float ratio = luminance(far) / max(luminance(sky_irradiance_over_pi(dir) * globals.exposure), 1e-4f);
        radiance = lerp(far, sky_radiance(dir, TAU_GI_GATHER_SKY_ANGLE) * globals.exposure,
                        smoothstep(TAU_GI_GATHER_SKY_LO, TAU_GI_GATHER_SKY_HI, ratio));
        src = TAU_GI_SRC_SKY;
    }
    else if (hit.t > TAU_GI_GATHER_RAY_MAX) { radiance = sample_irradiance_far(gi, far_at, dir) * to_view; }
    else
    {
        hit_t = hit.t;
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        const float3 hit_pos = origin + dir * hit.t;
        float3 hit_ng = hit_geo_normal(hit);
        if (dot(hit_ng, dir) > 0.0f) { hit_ng = -hit_ng; }
        changed = (inst.flags & TAU_INSTANCE_MOVING) != 0u ||
                  (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f);
        if (p.prev_color != 0u && hit.t <= TAU_GI_GATHER_SCREEN_MAX && screen_lookup(p, hit_pos, hit_ng, radiance))
        {
            src = TAU_GI_SRC_SCREEN;
        }
        else if (hit_from_outside(hit))
        {
            float3 cached;
            uint slot;
            if (cache_lookup(gi, hit_pos, hit_ng, cached, slot))
            {
                radiance = cached * to_view;
                src = TAU_GI_SRC_CACHE;
            }
            else
            {
                // a cache miss: the probes at the triangle's geometric normal, the albedo from a coarse level
                const SurfaceInput s = hit_surface(hit, dir, false);
                const MaterialSample m = hit_material(hit.instance, s, FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
                radiance = m.emission * globals.exposure + m.albedo * (1.0f - m.metallic) *
                                                               sample_irradiance(gi, s.position, s.geo_normal, -dir) *
                                                               to_view;
            }
        }
    }
    // through the fog between here and the hit: attenuated, its own light added (its source off the grid: the medium
    // lit like this pixel last frame)
    FogData* fog = fog_data();
    if (fog != nullptr)
    {
        const float3 prev = p.prev_gi != 0u ? max(getStorageImage(p.prev_gi)[px].rgb, 0.0f) : 0.0f;
        radiance = froxel_ray(fog, pos, dir, hit_t >= 0.0f ? hit_t : TAU_FOG_FAR, radiance,
                              fog_source(fog, pos, prev, globals.exposure), 1.0f);
    }
    const float lum = luminance(radiance);
    if (!all(isfinite(radiance)) || !(lum >= 0.0f)) { radiance = 0.0f; }
    else if (lum > TAU_GI_GATHER_FIREFLY) { radiance *= TAU_GI_GATHER_FIREFLY / lum; }

    float4 sh;
    float2 l1;
    sh_luma_project(dir, radiance, w, sh, l1);
    if (p.prev_sh != 0u) { blend_history(p, px, uv, pos, ng, changed, sh, l1); }
    write_out(p, gp, sh, l1, hit_t, src + (changed ? TAU_GI_SRC_MOVING : 0u), age);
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
    if (d > 0.0f && p.occlusion != 0u)
    {
        const float3 ng = oct_decode(getStorageImage(p.normal)[tid.xy].zw);
        vis = occlusion_at(p.occlusion, p.occlusion_guide, p.occlusion_scale, tid.xy, d, ng);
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
