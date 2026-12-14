import tau_color;
import tau_globals;
import tau_view;
import tau_trace;
import tau_hit_material;

#include "tau/rhi/shader_shared.h"

// one primary ray per pixel through the world's TLAS, independent of any raster pass
// a hit: t and the hit triangle's geometric normal facing the ray (t = -1 on a miss); the views draw raw values for
// the LDR output
struct RayHit
{
    float t;
    float3 normal;
    uint instance;
    TraceHit trace;
};

// the opaque mask, masked surfaces alpha tested
RayHit trace_primary(float3 origin, float3 dir)
{
    RayHit hit = {};
    hit.t = -1.0f;
    hit.instance = TAU_INSTANCE_NONE;
    if (!trace_closest(origin, dir, 1e30f, TAU_RAY_MASK_OPAQUE, hit.trace)) { return hit; }

    const SurfaceInput s = hit_surface(hit.trace, dir, false);
    hit.t = hit.trace.t;
    hit.normal = s.geo_normal;
    hit.instance = hit.trace.instance;
    return hit;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ray_view(uint3 tid: SV_DispatchThreadID)
{
    const RayViewParams p = getBufferAs<RayViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    // reverse z: any depth in (0, 1] lies on the ray
    const float2 uv = (float2(tid.xy) + 0.5f) / float2(size);
    const float4 w = unproject_rel(uv, 0.5f);
    const float3 origin = globals.camera_pos.xyz;
    const float3 dir = normalize(w.xyz / w.w);

    const RayHit hit = trace_primary(origin, dir);

    float3 c = float3(0.0f);
    // colours are linear already, raw values get decoded so the output's sRGB encode stores them as they are
    bool linear = false;
    if (hit.t >= 0.0f)
    {
        MaterialSample m = {};
        if (p.view >= TAU_DEBUG_VIEW_RAY_ALBEDO)
        {
            m = hit_material(hit.instance, hit_surface(hit.trace, dir, true), FixedLod(0.0f));
        }
        switch (p.view)
        {
        // log scale, white at 0.25 m, black past 250 m
        case TAU_DEBUG_VIEW_RAY_DISTANCE: c = 1.0f - saturate(log2(max(hit.t, 0.25f) / 0.25f) / log2(1e3f)); break;
        case TAU_DEBUG_VIEW_RAY_INSTANCE: c = hash_color(hit.instance); break;
        case TAU_DEBUG_VIEW_RAY_ALBEDO:
            c = m.albedo;
            linear = true;
            break;
        case TAU_DEBUG_VIEW_RAY_ROUGHNESS: c = m.roughness; break;
        case TAU_DEBUG_VIEW_RAY_METALLIC: c = m.metallic; break;
        // half bright at 1 nit, hue kept
        case TAU_DEBUG_VIEW_RAY_EMISSION:
            c = m.emission / (1.0f + max(m.emission.x, max(m.emission.y, m.emission.z)));
            linear = true;
            break;
        case TAU_DEBUG_VIEW_RAY_SHADING_NORMAL: c = m.normal * 0.5f + 0.5f; break;
        default: c = hit.normal * 0.5f + 0.5f; break;
        }
    }
    color[tid.xy] = float4(linear ? c : srgb_to_linear(c), 1.0f);
}
