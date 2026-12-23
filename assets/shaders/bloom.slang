// bloom (render/post/bloom.h): the HDR into a quarter of its size, then each level into the next by halves; back up,
// each level mixed with the coarser ones. The filters' weights add up to the same for every source texel: light keeps
// its energy and does not flicker as it moves across the texels
import tau_globals;

#include "tau/rhi/shader_shared.h"

static const float F16_MAX = 65504.0f;
// 16-bit stores round down on some devices: a little up, so a uniform image stays as it is through all levels
static const float STORE_BIAS = 1.0f + 1.0f / 8192.0f;

// one bad pixel would reach the whole image
float3 sane(float3 c) { return any(isnan(c)) ? float3(0.0f) : clamp(c, 0.0f, F16_MAX); }

// 3x3 bilinear taps over 6x6 pixels, [1 3 4 4 3 1] per axis
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bloom_first(uint3 tid: SV_DispatchThreadID)
{
    const BloomParams p = getBufferAs<BloomParams>(pc.object_buffer)[0];
    if (any(tid.xy >= p.dst_size)) { return; }
    Texture2D hdr = getTexture(p.src);
    SamplerState linear_clamp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 centre = float2(tid.xy) * 4.0f + 2.0f;
    const float2 texel = 1.0f / float2(p.src_size);

    float3 sum = 0.0f;
    [ForceUnroll]
    for (int y = -1; y <= 1; y++)
    {
        [ForceUnroll]
        for (int x = -1; x <= 1; x++)
        {
            const float2 uv = (centre + float2(x, y) * 1.75f) * texel;
            const float3 c = sane(hdr.SampleLevel(linear_clamp, uv, 0.0f).rgb);
            sum += (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f) * c;
        }
    }
    getStorageImage(p.dst)[tid.xy] = float4(sum * (STORE_BIAS / 16.0f), 1.0f);
}

// 4x4 texels, [1 3 3 1] per axis
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bloom_down(uint3 tid: SV_DispatchThreadID)
{
    const BloomParams p = getBufferAs<BloomParams>(pc.object_buffer)[0];
    if (any(tid.xy >= p.dst_size)) { return; }
    RWTexture2D<float4> src = getStorageImage(p.src);
    const int2 last = int2(p.src_size) - 1;
    const int2 base = int2(tid.xy) * 2 - 1;

    float3 sum = 0.0f;
    [ForceUnroll]
    for (int y = 0; y < 4; y++)
    {
        [ForceUnroll]
        for (int x = 0; x < 4; x++)
        {
            const float w = ((x == 0 || x == 3) ? 1.0f : 3.0f) * ((y == 0 || y == 3) ? 1.0f : 3.0f);
            sum += w * src[clamp(base + int2(x, y), int2(0), last)].rgb;
        }
    }
    getStorageImage(p.dst)[tid.xy] = float4(sum * (STORE_BIAS / 64.0f), 1.0f);
}

// the coarser level (src, linear) over this one (dst)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bloom_up(uint3 tid: SV_DispatchThreadID)
{
    const BloomParams p = getBufferAs<BloomParams>(pc.object_buffer)[0];
    if (any(tid.xy >= p.dst_size)) { return; }
    RWTexture2D<float4> src = getStorageImage(p.src);
    RWTexture2D<float4> dst = getStorageImage(p.dst);
    const int2 last = int2(p.src_size) - 1;
    const int2 near = int2(tid.xy) / 2;
    const int2 far = clamp(near + int2(tid.xy & 1u) * 2 - 1, int2(0), last);

    const float3 coarse = (9.0f * src[near].rgb + 3.0f * (src[int2(far.x, near.y)].rgb + src[int2(near.x, far.y)].rgb) +
                           src[far].rgb) /
                          16.0f;
    dst[tid.xy] = float4(lerp(dst[tid.xy].rgb, coarse, p.coarser) * STORE_BIAS, 1.0f);
}
