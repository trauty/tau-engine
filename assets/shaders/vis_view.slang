// debug views of the visibility buffer into the colour output (raw values, no post)
import tau_cull;
import tau_gbuffer;

#include "tau/rhi/shader_shared.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_view(uint3 tid: SV_DispatchThreadID)
{
    const VisViewParams p = getBufferAs<VisViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const uint id = getStorageImageUint(p.vis)[tid.xy];
    float3 c = 0.0f;
    if (id != TAU_VIS_NONE)
    {
        const uint cluster = id >> TAU_MESHLET_TRIANGLE_BITS;
        const uint2 e = getBufferAs<uint2>(p.clusters)[cluster];
        // the cluster's array position changes every frame (atomics): colours from instance + meshlet instead
        const uint meshlet_key = hash_u32(e.x) ^ (e.y & TAU_VIS_MESHLET_MASK);
        const uint triangle = id & ((1u << TAU_MESHLET_TRIANGLE_BITS) - 1u);
        switch (p.view)
        {
        case TAU_DEBUG_VIEW_VIS_INSTANCE: c = hash_color(e.x); break;
        case TAU_DEBUG_VIEW_VIS_MESHLET: c = hash_color(meshlet_key); break;
        case TAU_DEBUG_VIEW_VIS_TRIANGLE: c = hash_color(hash_u32(meshlet_key) ^ triangle); break;
        case TAU_DEBUG_VIEW_VIS_LOD: c = lod_tint((e.y >> TAU_VIS_LOD_SHIFT) & 7u); break;
        case TAU_DEBUG_VIEW_VIS_PHASE:
            c = (e.y >> TAU_VIS_PHASE_SHIFT) != 0u ? float3(1.0f, 0.35f, 0.1f) : float3(0.25f, 0.45f, 1.0f);
            break;
        // reverse z: depth = near / distance; log scale, white at 0.25 m, black past 250 m
        default:
        {
            const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
            const float t = d > 0.0f ? globals.projection[2][3] / d : 1e30f;
            c = 1.0f - saturate(log2(max(abs(t), 0.25f) / 0.25f) / log2(1e3f));
            break;
        }
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}

// the instance slot under one pixel (editor picking), ~0 for none
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_vis_pick()
{
    const VisPickParams p = getBufferAs<VisPickParams>(pc.object_buffer)[0];
    const uint id = getStorageImageUint(p.vis)[uint2(p.x, p.y)];
    const uint slot = id == TAU_VIS_NONE ? 0xFFFFFFFFu : getBufferAs<uint2>(p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    getStorageImageUint(p.result)[uint2(0, 0)] = slot;
}

// debug views of the G-buffer (raw values)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gbuffer_view(uint3 tid: SV_DispatchThreadID)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    float3 c = 0.0f;
    bool linear = false;
    switch (p.view)
    {
    // stored sRGB-encoded: decoded, the output encodes it again
    case TAU_DEBUG_VIEW_GBUFFER_ALBEDO:
        c = srgb_to_linear(getStorageImage(p.albedo)[tid.xy].rgb);
        linear = true;
        break;
    case TAU_DEBUG_VIEW_GBUFFER_GEO_NORMAL:
    {
        const float4 n = getStorageImage(p.normal)[tid.xy];
        c = all(n == 0.0f) ? 0.0f : oct_decode(n.zw) * 0.5f + 0.5f;
        break;
    }
    case TAU_DEBUG_VIEW_GBUFFER_ROUGHNESS: c = getStorageImage(p.material)[tid.xy].r; break;
    case TAU_DEBUG_VIEW_GBUFFER_METALLIC: c = getStorageImage(p.material)[tid.xy].g; break;
    // half bright at 1 nit, hue kept
    case TAU_DEBUG_VIEW_GBUFFER_EMISSION:
    {
        const float3 e = getStorageImage(p.emissive)[tid.xy].rgb;
        c = e / (1.0f + max(e.x, max(e.y, e.z)));
        linear = true;
        break;
    }
    // uv offset x 50, 0.5 is still
    case TAU_DEBUG_VIEW_GBUFFER_MOTION: c = float3(saturate(getStorageImage(p.motion)[tid.xy].xy * 50.0f + 0.5f), 0.5f); break;
    default:
    {
        const float4 n = getStorageImage(p.normal)[tid.xy];
        c = all(n == 0.0f) ? 0.0f : oct_decode(n.xy) * 0.5f + 0.5f;
        break;
    }
    }
    color[tid.xy] = float4(linear ? c : srgb_to_linear(c), 1.0f);
}
