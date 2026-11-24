// debug views of the visibility buffer into the colour output (raw values, no post)
import tau_cull;

#include "tau/rhi/shader_shared.h"

float3 srgb_to_linear(float3 c) { return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f)); }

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
        switch (p.view)
        {
        case TAU_DEBUG_VIEW_VIS_INSTANCE: c = hash_color(e.x); break;
        case TAU_DEBUG_VIEW_VIS_MESHLET: c = hash_color(cluster); break;
        case TAU_DEBUG_VIEW_VIS_TRIANGLE: c = hash_color(id); break;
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
