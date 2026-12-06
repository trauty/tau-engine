// SMAA's porting macros (smaa/SMAA.hlsl, SMAA_CUSTOM_SL) onto the bindless textures, for smaa.slang and
// smaa_t2x.slang: the includer imports tau_globals and sets SMAA_REPROJECTION. Compute has no derivatives: every sample
// at level 0, linear and clamped (SMAA asks for linear filtering everywhere; its point samples land on texel centres)

// set first in every kernel
static float4 smaa_rt_metrics;

#define SMAA_CUSTOM_SL 1
#define SMAA_PRESET_HIGH 1
#define SMAA_RT_METRICS smaa_rt_metrics
#define SMAATexture2D(tex) uint tex
#define SMAATexturePass2D(tex) tex
#define SMAASampleLevelZero(tex, coord) getTexture(tex).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), coord, 0.0f)
#define SMAASampleLevelZeroPoint(tex, coord) SMAASampleLevelZero(tex, coord)
#define SMAASampleLevelZeroOffset(tex, coord, offset)                                                                \
    getTexture(tex).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), coord, 0.0f, offset)
#define SMAASample(tex, coord) SMAASampleLevelZero(tex, coord)
#define SMAASamplePoint(tex, coord) SMAASampleLevelZero(tex, coord)
#define SMAASampleOffset(tex, coord, offset) SMAASampleLevelZeroOffset(tex, coord, offset)
#define SMAA_FLATTEN [flatten]
#define SMAA_BRANCH [branch]
// the G-buffer's motion is the uv offset to last frame, SMAA's velocity this frame's position minus last frame's
#define SMAA_DECODE_VELOCITY(sample) (-(sample).rg)
// the edge passes discard a pixel without edges: here it is written as "no edge"
#define discard return float2(0.0f, 0.0f)
#include "smaa/SMAA.hlsl"
#undef discard

// the 10-bit code nearest to e: the store's own conversion rounds a little low (final_pass.slang)
float3 smaa_to_10_bit(float3 e) { return floor(saturate(e) * 1023.0f + 0.5f) / 1023.0f; }

SmaaParams smaa_params() { return getBufferAs<SmaaParams>(pc.object_buffer)[0]; }

// the pixel centre's uv; false outside the image
bool smaa_begin(uint2 px, SmaaParams p, out float2 uv)
{
    smaa_rt_metrics = p.rt_metrics;
    uv = (float2(px) + 0.5f) * p.rt_metrics.xy;
    return all(float2(px) < p.rt_metrics.zw);
}
