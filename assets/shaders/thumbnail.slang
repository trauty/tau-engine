// one tile of the editor's thumbnail atlas, written sRGB-encoded:
// - a view's output: each texel the mean of 2x2, alpha the share of them where the depth has something (straight
//   alpha: the colour over the covered ones only), opaque without a depth
// - a 2D texture at the level that fits, letterboxed; a cube as its 2:1 panorama (-Z in the middle)
import tau_color;
import tau_globals;

#include "tau/rhi/shader_shared.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_thumbnail(uint3 tid: SV_DispatchThreadID)
{
    const ThumbnailParams p = getBufferAs<ThumbnailParams>(pc.object_buffer)[0];
    if (any(tid.xy >= p.tile)) { return; }

    float4 c = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (p.mode == TAU_THUMB_VIEW)
    {
        Texture2D src = getTexture(p.src);
        float3 sum = float3(0.0f, 0.0f, 0.0f);
        float covered = 0.0f;
        for (uint i = 0u; i < 4u; i++)
        {
            const int3 at = int3(int2(tid.xy) * 2 + int2(i & 1u, i >> 1u), 0);
            const float a = p.depth == TAU_BINDLESS_NONE ? 1.0f : (getTexture(p.depth).Load(at).r > 0.0f ? 1.0f : 0.0f);
            sum += src.Load(at).rgb * a;
            covered += a;
        }
        if (covered > 0.0f) { c = float4(sum / covered, covered * 0.25f); }
    }
    else
    {
        const float tile = float(p.tile);
        const bool cube = p.mode == TAU_THUMB_CUBE;
        const float2 size = cube ? float2(2.0f, 1.0f) : float2(p.src_size);
        const float2 drawn = size * (tile / max(size.x, size.y));
        const float2 uv = (float2(tid.xy) + 0.5f - (tile - drawn) * 0.5f) / drawn;
        if (all(uv >= 0.0f) && all(uv <= 1.0f))
        {
            if (cube)
            {
                const float phi = (uv.x - 0.5f) * 2.0f * PI;
                const float theta = (0.5f - uv.y) * PI;
                const float3 dir = float3(sin(phi) * cos(theta), sin(theta), -cos(phi) * cos(theta));
                c = float4(getTextureCube(p.src).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), dir, p.lod).rgb, 1.0f);
            }
            else
            {
                c = getTexture(p.src).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, p.lod);
            }
            c.rgb *= p.scale;
            if (p.tonemap != 0u) { c.rgb = c.rgb / (1.0f + c.rgb); }
        }
    }
    getStorageImage(p.dst)[p.dst_offset + tid.xy] = float4(linear_to_srgb(saturate(c.rgb)), saturate(c.a));
}
