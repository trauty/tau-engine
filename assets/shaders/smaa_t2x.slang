// SMAA T2x (render/post/smaa.h) in one pass: this frame's neighbourhood blending with the speed beside it (kept for
// next frame), resolved with last frame's blend, reprojected by the motion and weighted down where the speed changed
// (SMAAResolvePS; the speed in its own R8 image: RGB10A2 keeps 2 bits of alpha). Edges and weights: smaa.slang
import tau_globals;

#include "tau/rhi/shader_shared.h"

#define SMAA_REPROJECTION 1
#include "smaa_bindless.hlsl"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_smaa_t2x(uint3 tid: SV_DispatchThreadID)
{
    const SmaaParams p = smaa_params();
    float2 uv;
    if (!smaa_begin(tid.xy, p, uv)) { return; }
    float4 offset;
    SMAANeighborhoodBlendingVS(uv, offset);
    // this frame's blend, its speed (the blended velocity) beside it: next frame's previous
    const float4 c = SMAANeighborhoodBlendingPS(uv, offset, p.color, p.weights, p.motion);
    const float3 current = smaa_to_10_bit(c.rgb);
    getStorageImage(p.out)[tid.xy] = float4(current, 1.0f);
    getStorageImage(p.speed)[tid.xy] = float4(c.a, 0.0f, 0.0f, 0.0f);
    float3 resolved = current;
    if (p.prev != TAU_NULL_HANDLE)
    {
        // as SMAAResolvePS: last frame's blend where the pixel was, weighted down where the speed changed; the
        // speed as stored (8 bits)
        const float a = round(saturate(c.a) * 255.0f) / 255.0f;
        const float2 velocity = -SMAA_DECODE_VELOCITY(SMAASamplePoint(p.motion, uv));
        const float2 prev_uv = uv + velocity;
        const float3 previous = SMAASamplePoint(p.prev, prev_uv).rgb;
        const float prev_a = SMAASamplePoint(p.prev_speed, prev_uv).r;
        const float delta = abs(a * a - prev_a * prev_a) / 5.0f;
        const float weight = 0.5f * saturate(1.0f - sqrt(delta) * SMAA_REPROJECTION_WEIGHT_SCALE);
        resolved = smaa_to_10_bit(lerp(current, previous, weight));
    }
    getStorageImage(p.resolved)[tid.xy] = float4(resolved, 1.0f);
}
