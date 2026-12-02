// the screen GI's gather (gi_screen.h): one cosine ray per gather texel, from this frame's pick in its block. The hit's
// radiance, in order: last frame's lit image where the hit is the visible surface there (up to SCREEN_MAX m), the
// radiance cache (front faces, lookup only), the hit's material at a coarse texture level x the probes (a front face
// the cache misses; back faces stay black); past RAY_MAX m the far field there, a miss that far field blended into the
// sky. Projected into the luma SH pair, pre-exposed. The views read the nearest texel at each pixel
import tau_classes;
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

void write_out(GiGatherParams p, uint2 gp, float4 sh, float2 l1, float hit_t, uint src, float age)
{
    getStorageImage(p.sh)[gp] = sh;
    getStorageImage(p.l1)[gp] = float4(l1, 0.0f, 0.0f);
    getStorageImageUint(p.aux)[gp] = aux_pack(hit_t, src, age);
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
        getStorageImageUint(p.guide)[gp] = guide_pack(0.0f, float3(0.0f, 0.0f, 1.0f));
        write_out(p, gp, 0.0f, 0.0f, -1.0f, TAU_GI_SRC_NONE, 255.0f);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float4 w4 = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    const float3 pos = globals.camera_pos.xyz + w4.xyz / w4.w;
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);
    getStorageImageUint(p.guide)[gp] = guide_pack(depth, ng);
    // the history's frame count while the view moves (the full-res history's, none yet), else long
    const float age = p.young != 0u ? 0.0f : 255.0f;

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
    else if (hit.t > TAU_GI_GATHER_RAY_MAX)
    {
        radiance = sample_irradiance_far(gi, far_at, dir) * to_view;
    }
    else
    {
        hit_t = hit.t;
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        const float3 hit_pos = origin + dir * hit.t;
        float3 hit_ng = hit_geo_normal(hit);
        if (dot(hit_ng, dir) > 0.0f) { hit_ng = -hit_ng; }
        changed = (inst.flags & TAU_INSTANCE_MOVING) != 0u ||
                  (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f);
        float3 cached;
        uint slot;
        if (p.prev_color != 0u && hit.t <= TAU_GI_GATHER_SCREEN_MAX && screen_lookup(p, hit_pos, hit_ng, radiance))
        {
            src = TAU_GI_SRC_SCREEN;
        }
        else if (hit.front_face && cache_lookup(gi, hit_pos, hit_ng, cached, slot))
        {
            radiance = cached * to_view;
            src = TAU_GI_SRC_CACHE;
        }
        else if (hit.front_face)
        {
            // a cache miss: the probes at the triangle's geometric normal, the albedo from a coarse level
            const SurfaceInput s = hit_surface(hit, dir, false);
            const MaterialSample m = hit_material(hit.instance, s, FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
            radiance = m.emission * globals.exposure +
                       m.albedo * (1.0f - m.metallic) * sample_irradiance(gi, s.position, s.geo_normal, -dir) * to_view;
        }
    }
    const float lum = luminance(radiance);
    if (!all(isfinite(radiance)) || !(lum >= 0.0f)) { radiance = 0.0f; }
    else if (lum > TAU_GI_GATHER_FIREFLY) { radiance *= TAU_GI_GATHER_FIREFLY / lum; }

    float4 sh;
    float2 l1;
    sh_luma_project(dir, radiance, w, sh, l1);
    write_out(p, gp, sh, l1, hit_t, src + (changed ? TAU_GI_SRC_MOVING : 0u), age);
}

// the nearest gather texel at each pixel: GI only (the denoised gather) and GI gather (the raw one) as E / pi on a
// white surface (pre-exposed, the sky where nothing is drawn), the gather's source as display colours (sky blue,
// screen green, cache yellow, far field / fallback / back face red, nothing black)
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
    if (d <= 0.0f)
    {
        color[tid.xy] = float4(sky_background(tid.xy) * globals.exposure, 1.0f);
        return;
    }
    const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy);
    color[tid.xy] = float4(gather_irradiance(p.sh, p.l1, gp, n), 1.0f);
}
