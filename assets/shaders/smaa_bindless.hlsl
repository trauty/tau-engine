// SMAA's porting macros (smaa/SMAA.hlsl, SMAA_CUSTOM_SL) onto the bindless textures, for smaa.slang and
// smaa_t2x.slang: the includer imports tau_globals and tau_color and sets SMAA_REPROJECTION. Compute has no
// derivatives: every sample at level 0, linear and clamped (SMAA asks for linear filtering everywhere; its point samples
// land on texel centres)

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

// a texel of an sRGB-encoded image, clamped to it: rgb linear, a as stored
float4 smaa_load_linear(uint tex, int2 px)
{
    const float4 c = getTexture(tex).Load(int3(clamp(px, int2(0), int2(SMAA_RT_METRICS.zw) - 1), 0));
    return float4(srgb_to_linear(c.rgb), c.a);
}

// SMAANeighborhoodBlendingPS on the encoded display image, blending in linear light (SMAA's sRGB view filters decoded
// texels): the result encoded, with SMAA_REPROJECTION the speed in alpha
float4 smaa_blend(float2 texcoord, float4 offset, uint color, uint weights, uint velocity_tex)
{
    float4 a;
    a.x = SMAASample(weights, offset.xy).a;
    a.y = SMAASample(weights, offset.zw).g;
    a.wz = SMAASample(weights, texcoord).xz;
    const int2 px = int2(texcoord * SMAA_RT_METRICS.zw);
    float4 c;
    float2 velocity = 0.0f;
    if (dot(a, 1.0f) < 1e-5f)
    {
        c = getTexture(color).Load(int3(px, 0));
#if SMAA_REPROJECTION
        velocity = SMAA_DECODE_VELOCITY(SMAASampleLevelZero(velocity_tex, texcoord));
#endif
    }
    else
    {
        // the larger direction's two neighbours, each mixed in by its weight (SMAA's bilinear fetches at a.x / a.y
        // texels towards +x / +y and a.z / a.w towards -x / -y)
        const bool h = max(a.x, a.z) > max(a.y, a.w);
        const float2 f = h ? a.xz : a.yw;
        const int2 step = h ? int2(1, 0) : int2(0, 1);
        const float4 c0 = smaa_load_linear(color, px);
        const float2 w = f / (f.x + f.y);
        c = w.x * lerp(c0, smaa_load_linear(color, px + step), f.x) +
            w.y * lerp(c0, smaa_load_linear(color, px - step), f.y);
        c.rgb = linear_to_srgb(c.rgb);
#if SMAA_REPROJECTION
        const float4 coord = mad(h ? float4(a.x, 0.0f, a.z, 0.0f) : float4(0.0f, a.y, 0.0f, a.w),
                                 float4(SMAA_RT_METRICS.xy, -SMAA_RT_METRICS.xy), texcoord.xyxy);
        velocity = w.x * SMAA_DECODE_VELOCITY(SMAASampleLevelZero(velocity_tex, coord.xy)) +
                   w.y * SMAA_DECODE_VELOCITY(SMAASampleLevelZero(velocity_tex, coord.zw));
#endif
    }
#if SMAA_REPROJECTION
    c.a = sqrt(5.0f * length(velocity));
#endif
    return c;
}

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
