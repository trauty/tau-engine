// depth pyramids: each level the farthest (reverse z: smallest) or the closest (largest) depth of the 2x2 texels
// above; sizes round up, so the edge texels clamp and every texel above is covered
// - one group: a 16x16 tile of the first level (one texel per thread), then down to 1x1 in groupshared (count levels)
// - texels past a level's edge hold the reduction's identity, so a clamped 2x2 equals the reduction over the in-range
//   texels
import tau_globals;

#include "tau/rhi/shader_shared.h"

#define HIZ_TILE 16u
groupshared float gs_hiz[HIZ_TILE * HIZ_TILE];

float reduce4(bool closest, float a, float b, float c, float d)
{ return closest ? max(max(a, b), max(c, d)) : min(min(a, b), min(c, d)); }

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_hiz_reduce(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uint3 tid: SV_DispatchThreadID)
{
    const HizParams h = getBufferAs<HizParams>(pc.object_buffer)[0];
    const bool closest = h.closest != 0u;
    float d = closest ? -3.4e38f : 3.4e38f;
    if (all(tid.xy < h.dst_size[0]))
    {
        const int2 s0 = int2(tid.xy) * 2;
        const int2 s1 = min(s0 + 1, int2(h.src_size) - 1);
        if (h.from_depth != 0u)
        {
            Texture2D src = getTexture(h.src);
            d = reduce4(closest, src.Load(int3(s0, 0)).r, src.Load(int3(s1.x, s0.y, 0)).r,
                        src.Load(int3(s0.x, s1.y, 0)).r, src.Load(int3(s1, 0)).r);
        }
        else
        {
            RWTexture2D<float4> src = getStorageImage(h.src);
            d = reduce4(closest, src[s0].r, src[int2(s1.x, s0.y)].r, src[int2(s0.x, s1.y)].r, src[s1].r);
        }
        getStorageImage(h.dst[0])[tid.xy] = float4(d, 0.0f, 0.0f, 0.0f);
    }
    gs_hiz[local.y * HIZ_TILE + local.x] = d;

    for (uint level = 1u; level < h.count; level++)
    {
        const uint n = HIZ_TILE >> level;
        const bool active = all(local.xy < n);
        GroupMemoryBarrierWithGroupSync();
        if (active)
        {
            const uint i = 2u * local.y * HIZ_TILE + 2u * local.x;
            d = reduce4(closest, gs_hiz[i], gs_hiz[i + 1u], gs_hiz[i + HIZ_TILE], gs_hiz[i + HIZ_TILE + 1u]);
        }
        GroupMemoryBarrierWithGroupSync();
        if (active)
        {
            gs_hiz[local.y * HIZ_TILE + local.x] = d;
            const uint2 dst = group.xy * n + local.xy;
            if (all(dst < h.dst_size[level])) { getStorageImage(h.dst[level])[dst] = float4(d, 0.0f, 0.0f, 0.0f); }
        }
    }
}
