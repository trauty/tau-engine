// SMAA 1x on the display image (render/post/smaa.h): luma edges on the encoded image, the blending weights along
// them, the neighbourhood blending in linear light; T2x's blend and resolve: smaa_t2x.slang
import tau_color;
import tau_globals;

#include "tau/rhi/shader_shared.h"

#define SMAA_REPROJECTION 0
#include "smaa_bindless.hlsl"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_smaa_edges(uint3 tid: SV_DispatchThreadID)
{
    const SmaaParams p = smaa_params();
    float2 uv;
    if (!smaa_begin(tid.xy, p, uv)) { return; }
    float4 offset[3];
    SMAAEdgeDetectionVS(uv, offset);
    getStorageImage(p.edges)[tid.xy] = float4(SMAALumaEdgeDetectionPS(uv, offset, p.color), 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_smaa_weights(uint3 tid: SV_DispatchThreadID)
{
    const SmaaParams p = smaa_params();
    float2 uv;
    if (!smaa_begin(tid.xy, p, uv)) { return; }
    float2 pixcoord;
    float4 offset[3];
    SMAABlendingWeightCalculationVS(uv, pixcoord, offset);
    getStorageImage(p.weights)[tid.xy] =
        SMAABlendingWeightCalculationPS(uv, pixcoord, offset, p.edges, p.area, p.search, p.subsample);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_smaa_blend(uint3 tid: SV_DispatchThreadID)
{
    const SmaaParams p = smaa_params();
    float2 uv;
    if (!smaa_begin(tid.xy, p, uv)) { return; }
    float4 offset;
    SMAANeighborhoodBlendingVS(uv, offset);
    const float4 c = smaa_blend(uv, offset, p.color, p.weights, TAU_BINDLESS_NONE);
    getStorageImage(p.out)[tid.xy] = float4(smaa_to_10_bit(c.rgb), 1.0f);
}
