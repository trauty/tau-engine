// SMAA T2x (render/post/smaa.h) in one pass: this frame's neighbourhood blending with the speed in alpha (kept for
// next frame as RGBA8), resolved with last frame's blend, reprojected by the motion and weighted down where the speed
// changed (SMAAResolvePS), both mixes in linear light. Edges and weights: smaa.slang
import tau_color;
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
    // this frame's blend, its speed (the blended velocity) in alpha: next frame's previous, at 8 bits (last frame's
    // weighs at most half: <= 0.25 LSB of the 8-bit output before its dither); the speed as stored
    const float4 c = smaa_blend(uv, offset, p.color, p.weights, p.motion);
    const float a = round(saturate(c.a) * 255.0f) / 255.0f;
    getStorageImage(p.out)[tid.xy] = float4(floor(saturate(c.rgb) * 255.0f + 0.5f) / 255.0f, a);
    const float3 current = smaa_to_10_bit(c.rgb);
    float3 resolved = current;
    if (p.prev != TAU_BINDLESS_NONE)
    {
        // as SMAAResolvePS: last frame's blend where the pixel was (its nearest texel: SMAA's point sample), weighted
        // down where the speed changed
        const float2 velocity = -SMAA_DECODE_VELOCITY(SMAASamplePoint(p.motion, uv));
        const float4 previous = smaa_load_linear(p.prev, int2(floor((uv + velocity) * p.rt_metrics.zw)));
        const float delta = abs(a * a - previous.a * previous.a) / 5.0f;
        float weight = 0.5f * saturate(1.0f - sqrt(delta) * SMAA_REPROJECTION_WEIGHT_SCALE);
        // particles move on their own: last frame's are elsewhere
        if (p.coverage != TAU_BINDLESS_NONE) { weight *= saturate(getTexture(p.coverage).Load(int3(int2(tid.xy), 0)).a); }
        resolved = smaa_to_10_bit(linear_to_srgb(lerp(srgb_to_linear(current), previous.rgb, weight)));
    }
    getStorageImage(p.resolved)[tid.xy] = float4(resolved, 1.0f);
}
