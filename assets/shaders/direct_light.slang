// the lit HDR from the G-buffer: sun, point/spot/area lights, emission and the sky ambient until GI, pre-exposed
import tau_globals;
import tau_gbuffer;
import tau_lighting;
import tau_sky;

#include "tau/rhi/shader_shared.h"

static const uint CONTACT_STEPS = 12;
// a depth-buffer surface in front of the ray by more than this is not an occluder (m)
static const float CONTACT_THICKNESS = 0.03f;

// a short march towards the sun through the depth buffer, for the contact the cascades' normal offset and resolution
// lose; 0: occluded
float contact_shadow(uint depth_id, float3 pos, float3 ng, float jitter)
{
    const float3 o = pos + ng * 0.02f;
    for (uint i = 0; i < CONTACT_STEPS; i++)
    {
        const float3 q =
            o + globals.sun_dir.xyz * (globals.sun_contact_len * (float(i) + jitter) / float(CONTACT_STEPS));
        const float4 clip = mul(globals.view_proj, float4(q, 1.0f));
        if (clip.w <= 1e-4f) { return 1.0f; }
        const float3 ndc = clip.xyz / clip.w;
        const float2 uv = ndc.xy * 0.5f + 0.5f;
        if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return 1.0f; }
        const float d = getTexture(depth_id).Load(int3(int2(uv * float2(globals.render_size)), 0)).r;
        // reverse z: d > ndc.z is a surface in front of q, 1 - ndc.z / d its relative distance to q
        if (d > ndc.z * 1.0001f && (1.0f - ndc.z / d) * clip.w < CONTACT_THICKNESS) { return 0.0f; }
    }
    return 1.0f;
}

// AREA = 0: no slot holds an area light, the LTC code compiled out
void direct_light<let AREA : int>(uint3 tid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (depth <= 0.0f)
    {
        out_hdr[tid.xy] = float4(sky_background(tid.xy) * globals.exposure, 1.0f);
        return;
    }

    const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    const float3 rel = w.xyz / w.w;
    const float3 pos = globals.camera_pos.xyz + rel;
    const float3 v = normalize(-rel);
    const float4 nrm = getStorageImage(p.normal)[tid.xy];
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);
    const float3 albedo = getTexture(p.albedo).Load(int3(tid.xy, 0)).rgb;
    const float2 mat = getStorageImage(p.material)[tid.xy].rg;
    // pre-exposed by the resolve
    const float3 emission = getStorageImage(p.emissive)[tid.xy].rgb;

    float3 radiance;
    if (p.sun_vis != 0u)
    {
        const float sv = getStorageImage(p.sun_vis)[tid.xy].x;
        radiance = eval_sun_unshadowed(ng, n, v, albedo, mat.x, mat.y) * (sv >= 0.0f ? sv : 1.0f);
    }
    else
    {
        radiance = eval_sun(pos, ng, n, v, albedo, mat.x, mat.y);
    }
    const bool maps = (globals.sun_flags & TAU_SUN_MAPS) != 0u;
    if (maps && globals.sun_contact_len > 0.0f && any(radiance > 0.0f))
    {
        radiance *= contact_shadow(p.depth, pos, ng, 0.0f);
    }
    radiance += eval_local_lights<AREA>(p.lights, pos, ng, n, v, albedo, mat.x, mat.y);
    if (globals.ambient_scale > 0.0f)
    {
        radiance += albedo * (1.0f - mat.y) * sky_irradiance_over_pi(n) * globals.ambient_scale;
        radiance += sky_specular(specular_dominant_dir(n, v, mat.x), mat.x) * globals.ambient_scale *
                    env_brdf(n, v, albedo, mat.x, mat.y);
    }
    out_hdr[tid.xy] = float4(radiance * globals.exposure + emission, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light(uint3 tid: SV_DispatchThreadID) { direct_light<0>(tid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light_area(uint3 tid: SV_DispatchThreadID) { direct_light<1>(tid); }
