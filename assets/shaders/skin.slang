import tau_globals;

#include "tau/rhi/shader_shared.h"

// one thread per vertex of a deformed copy (render/skinning.cpp): the rest pose plus weighted morph deltas, through
// the blend of up to four joint matrices, the copy's previous positions first take what it held (this pose on the
// first frame), so motion vectors see last frame's pose there

float3 load3(float* p, uint i) { return float3(p[i * 3 + 0], p[i * 3 + 1], p[i * 3 + 2]); }

void store3(float* p, uint i, float3 v)
{
    p[i * 3 + 0] = v.x;
    p[i * 3 + 1] = v.y;
    p[i * 3 + 2] = v.z;
}

float3 normalized(float3 v) { return v * rsqrt(max(dot(v, v), 1e-20f)); }

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    const SkinParams p = getBufferAs<SkinParams>(pc.object_buffer)[0];
    const uint v = tid.x;
    const uint count = p.vertex_count;
    if (v >= count) { return; }

    float3 pos = load3((float*)p.positions, v);
    float3 n = load3((float*)p.normals, v);
    float4 t = loadAligned<16>((float4*)p.tangents + v);

    if (p.morphs != 0)
    {
        float* weights = (float*)p.weights;
        for (uint k = 0; k < p.target_count; k++)
        {
            const float w = weights[k];
            if (w == 0.0f) { continue; }
            float* target = (float*)(p.morphs + uint64_t(k) * count * 24);
            pos += w * load3(target, v);
            n += w * load3(target + count * 3, v);
        }
    }

    if (p.skin != 0)
    {
        const uint4 k = loadAligned<16>((uint4*)p.skin + v);
        const uint4 j = uint4(k.x & 0xFFFFu, k.x >> 16, k.y & 0xFFFFu, k.y >> 16);
        const float4 w = float4(k.z & 0xFFFFu, k.z >> 16, k.w & 0xFFFFu, k.w >> 16) * (1.0f / 65535.0f);
        float4* palette = (float4*)p.palette;

        float4 r0 = 0.0f;
        float4 r1 = 0.0f;
        float4 r2 = 0.0f;
        [unroll]
        for (uint q = 0; q < 4; q++)
        {
            if (w[q] > 0.0f)
            {
                r0 += w[q] * loadAligned<16>(palette + j[q] * 3 + 0);
                r1 += w[q] * loadAligned<16>(palette + j[q] * 3 + 1);
                r2 += w[q] * loadAligned<16>(palette + j[q] * 3 + 2);
            }
        }
        const float4 h = float4(pos, 1.0f);
        pos = float3(dot(r0, h), dot(r1, h), dot(r2, h));
        n = float3(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n));
        if (t.w != 0.0f) { t.xyz = float3(dot(r0.xyz, t.xyz), dot(r1.xyz, t.xyz), dot(r2.xyz, t.xyz)); }
    }

    float* copy = (float*)p.copy;
    const float3 previous = (p.flags & TAU_SKIN_FIRST) != 0 ? pos : load3(copy, v);
    store3(copy + count * 3, v, previous);
    store3(copy, v, pos);
    store3(copy + count * 6, v, normalized(n));
    float* tangents = (float*)(p.copy + p.tangents_at);
    const float4 tangent = t.w != 0.0f ? float4(normalized(t.xyz), t.w) : t;
    tangents[v * 4 + 0] = tangent.x;
    tangents[v * 4 + 1] = tangent.y;
    tangents[v * 4 + 2] = tangent.z;
    tangents[v * 4 + 3] = tangent.w;
}
