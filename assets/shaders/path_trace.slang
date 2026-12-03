import tau_globals;
import tau_trace;
import tau_classes;
import tau_decals;
import tau_lighting;
import tau_sampling;
import tau_sky;

#include "tau/rhi/shader_shared.h"

// the reference path tracer, ground truth for the raster passes: primary rays traced too, every class through its
// surface() (decals applied, mip 0, normal maps), physical lights (each traced, every opaque surface blocks), the sky
// on a miss and nowhere else, no clamp. Full mode: one sample of a mixture of GGX visible normals and the cosine lobe;
// direct: full's first hit only; the others Lambert only. One sample per pixel and dispatch, summed until the cap

static const float PI = 3.14159265358979f;

// Russian roulette from the second bounce; false: the path ends
bool roulette(uint bounce, inout float3 throughput, inout uint rng)
{
    if (bounce < 2u) { return true; }
    const float q = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05f, 0.95f);
    if (rng_next(rng) > q) { return false; }
    throughput /= q;
    return true;
}

// the directional light seen along a direction in its disc from p (offset), times its illuminance; 0 below the
// geometric surface
float3 dir_light_seen(float3 p, float3 ng, float3 l)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u || dot(ng, l) <= 0.0f) { return 0.0f; }
    if (!trace_visible(offset_ray_origin(p, ng), l, 1e5f, TAU_RAY_MASK_OPAQUE)) { return 0.0f; }
    return globals.dir_light_illuminance.rgb;
}

float3 trace_path(PathTraceParams p, uint2 pixel, uint2 size)
{
    uint rng = rng_seed(pixel, p.sample + p.seed * 0x9E3779B9u);
    const float2 jitter = float2(rng_next(rng), rng_next(rng));
    // reverse z: any depth in (0, 1] lies on the ray
    const float2 uv = (float2(pixel) + jitter) / float2(size);
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, 0.5f, 1.0f));
    float3 origin = globals.camera_pos.xyz;
    float3 dir = normalize(w.xyz / w.w);

    const bool direct_only = p.mode == TAU_PT_MODE_DIRECT;
    const bool diffuse_only = p.mode != TAU_PT_MODE_FULL && !direct_only;
    const uint indirect = p.mode == TAU_PT_MODE_INDIRECT ? 1u : p.mode == TAU_PT_MODE_IRRADIANCE ? 2u : 0u;
    float3 radiance = 0.0f;
    float3 throughput = 1.0f;
    for (uint bounce = 0u; bounce <= p.max_bounces; ++bounce)
    {
        TraceHit hit;
        if (!trace_closest(origin, dir, 1e5f, TAU_RAY_MASK_OPAQUE, hit))
        {
            // irradiance: sky pixels have none
            if (bounce > 0u || indirect != 2u) { radiance += throughput * sky_radiance(dir, 0.0f); }
            break;
        }
        const SurfaceInput s = hit_surface(hit, dir, true);
        MaterialSample m = hit_material(hit.instance, s, FixedLod(0.0f));
        if (p.decals.count != 0u)
        {
            const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
            // light-backed decal emission: seen directly, lit into the scene by its area light
            const uint gi = bounce > 0u && p.decal_gi != 0u ? TAU_DECAL_CONTEXT_GI : 0u;
            apply_decals(p.decals, globals.camera_pos.xyz, s, float3(0.0f), float3(0.0f), decal_receive(inst) | gi,
                         FixedLod(0.0f), m);
        }
        // indirect: no emission or light at the first hit
        const bool primary_direct = bounce == 0u && indirect != 0u;
        if (!primary_direct) { radiance += throughput * m.emission; }
        if (bounce == p.max_bounces) { break; }

        const float3 v = -dir;
        const float3 ng = s.geo_normal;
        // the shading normal bent towards the viewer where it faces away
        float3 ns = m.normal;
        if (dot(ns, v) < 1e-3f) { ns = normalize(ns + ng * (1e-3f - dot(ns, v))); }
        const float3 sl =
            sample_cone(globals.dir_light_direction.xyz, globals.dir_light_cos, float2(rng_next(rng), rng_next(rng)));

        if (!diffuse_only)
        {
            const float rough = max(m.roughness, 0.03f);
            const float a = rough * rough;
            if (!primary_direct)
            {
                const float3 dir_light = dir_light_seen(s.position, ng, sl);
                if (any(dir_light > 0.0f))
                {
                    radiance += throughput * eval_brdf_cos(ns, v, sl, m.albedo, rough, m.metallic) * dir_light;
                }
                radiance += throughput * trace_local_lights(p.lights, s.position, ng, ns, v, m.albedo, rough,
                                                            m.metallic, float2(rng_next(rng), rng_next(rng)));
            }
            if (direct_only) { break; }

            // the lobe by the expected weights: Fresnel at F0 against the diffuse albedo
            const float3 f0 = lerp(float3(0.04f), m.albedo, m.metallic);
            const float ws = luminance(f0) + 0.1f * (1.0f - rough);
            const float wd = luminance(m.albedo * (1.0f - m.metallic));
            const float p_s = clamp(ws / max(ws + wd, 1e-4f), 0.1f, 0.9f);
            float3 tb, bb;
            make_basis(ns, tb, bb);
            float3 next;
            if (rng_next(rng) < p_s)
            {
                const float3 v_l = float3(dot(v, tb), dot(v, bb), dot(v, ns));
                const float3 h_l = sample_ggx_vndf(v_l, a, float2(rng_next(rng), rng_next(rng)));
                next = reflect(-v, tb * h_l.x + bb * h_l.y + ns * h_l.z);
            }
            else
            {
                next = sample_cosine(ns, float2(rng_next(rng), rng_next(rng)));
            }
            const float pdf = p_s * pdf_ggx_vndf(ns, v, next, a) + (1.0f - p_s) * max(dot(ns, next), 0.0f) / PI;
            if (dot(next, ng) <= 0.0f || dot(next, ns) <= 0.0f || pdf <= 1e-6f) { break; }
            throughput *= eval_brdf_cos(ns, v, next, m.albedo, rough, m.metallic) / pdf;
            if (!roulette(bounce, throughput, rng)) { break; }
            origin = offset_ray_origin(s.position, ng);
            dir = next;
            continue;
        }

        // irradiance: a white first surface gives E / pi
        const float3 albedo = bounce == 0u && indirect == 2u ? float3(1.0f) : m.albedo * (1.0f - m.metallic);
        if (!primary_direct)
        {
            const float nl = dot(ns, sl);
            if (nl > 0.0f) { radiance += throughput * albedo / PI * nl * dir_light_seen(s.position, ng, sl); }
            radiance += throughput * trace_local_lights(p.lights, s.position, ng, ns, v, albedo, -1.0f, 0.0f,
                                                        float2(rng_next(rng), rng_next(rng)));
        }
        const float3 next = sample_cosine(ns, float2(rng_next(rng), rng_next(rng)));
        if (dot(next, ng) <= 0.0f) { break; }
        // cos / pdf cancels Lambert's 1 / pi
        throughput *= albedo;
        if (!roulette(bounce, throughput, rng)) { break; }
        origin = offset_ray_origin(s.position, ng);
        dir = next;
    }
    if (any(isnan(radiance)) || any(isinf(radiance))) { radiance = 0.0f; }
    return radiance;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_path_trace(uint3 tid: SV_DispatchThreadID)
{
    const PathTraceParams p = getBufferAs<PathTraceParams>(pc.object_buffer)[0];
    RWTexture2D<float4> accum = getStorageImage(p.accum);
    uint2 size;
    accum.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    float4 acc = p.reset != 0u ? float4(0.0f) : accum[tid.xy];
    if (p.trace != 0u)
    {
        acc += float4(trace_path(p, tid.xy, size), 1.0f);
        accum[tid.xy] = acc;
    }
    getStorageImage(p.out)[tid.xy] = float4(acc.a > 0.0f ? acc.rgb / acc.a * globals.exposure : 0.0f, 1.0f);
}
