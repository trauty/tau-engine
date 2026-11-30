// the lit HDR from the G-buffer: sun, point/spot/area lights, emission and the ambient fallback until GI, pre-exposed
import tau_globals;
import tau_gbuffer;
import tau_lighting;

#include "tau/rhi/shader_shared.h"

// AREA = 0: no slot holds an area light, the LTC code compiled out
void direct_light<let AREA : int>(uint3 tid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (depth <= 0.0f)
    {
        out_hdr[tid.xy] = float4(globals.sky_radiance.rgb * globals.exposure, 1.0f);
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

    float3 radiance = eval_sun(pos, ng, n, v, albedo, mat.x, mat.y);
    radiance += eval_local_lights<AREA>(p.lights, pos, ng, n, v, albedo, mat.x, mat.y);
    radiance += albedo * (1.0f - mat.y) * globals.sky_radiance.rgb * globals.ambient_scale;
    out_hdr[tid.xy] = float4(radiance * globals.exposure + emission, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light(uint3 tid: SV_DispatchThreadID) { direct_light<0>(tid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light_area(uint3 tid: SV_DispatchThreadID) { direct_light<1>(tid); }
