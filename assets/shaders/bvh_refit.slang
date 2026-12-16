// software BVHs of deformed parts (bvh.h): the leaf triangles from this frame's vertices, then the nodes depth by
// depth from the deepest, each from its children's boxes (the tree stays the source mesh's)
import tau_meshlet;

#include "tau/rhi/shader_shared.h"

// the smallest e with 255 * 2^e >= extent, held to normal floats (bvh.cpp quant_exp)
int quant_exp(float extent)
{
    if (!(extent > 0.0f)) { return -126; }
    const uint b = asuint(extent * (1.0f / 255.0f));
    const int e = int((b >> 23) & 255u) - 127;
    if (e < -126) { return -126; }
    if (e > 125) { return 126; }
    return (b & 0x7FFFFFu) != 0u ? e + 1 : e;
}

float exp2i(int e) { return asfloat(uint(127 + e) << 23); }

// q with origin + q * scale at or outside the child's side, as floats compute it (bvh.cpp quantize)
uint2 quantize(float origin, float scale, float lo, float hi)
{
    const float inv = 1.0f / scale;
    int l = clamp(int(floor((lo - origin) * inv)), 0, 255);
    while (l > 0 && origin + float(l) * scale > lo) { l--; }
    int h = clamp(int(ceil((hi - origin) * inv)), 0, 255);
    while (h < 255 && origin + float(h) * scale < hi) { h++; }
    return uint2(uint(l), uint(h));
}

// one thread per triangle, a row per item
[shader("compute")]
[numthreads(64, 1, 1)]
void refit_triangles(uint3 tid: SV_DispatchThreadID)
{
    const BvhRefitParams p = getBufferAs<BvhRefitParams>(pc.object_buffer)[0];
    const BvhRefitItem item = getBufferAs<BvhRefitItem>(p.items)[tid.y];
    if (tid.x >= item.triangles) { return; }
    float4* tri = (float4*)(item.blob + uint64_t(item.triangle_block + tid.x * 3u) * 16u);
    const uint prim = asuint(tri[0].w);
    const MeshPart part = getBufferAs<MeshPart>(item.part)[0];
    const uint3 v = primitive_triangle(part, prim);
    tri[0] = float4(part_position(part, v.x), asfloat(prim));
    tri[1] = float4(part_position(part, v.y), 0.0f);
    tri[2] = float4(part_position(part, v.z), 0.0f);
}

// one thread per node of a depth (p.level from the deepest), a row per item
[shader("compute")]
[numthreads(64, 1, 1)]
void refit_nodes(uint3 tid: SV_DispatchThreadID)
{
    const BvhRefitParams p = getBufferAs<BvhRefitParams>(pc.object_buffer)[0];
    const BvhRefitItem item = getBufferAs<BvhRefitItem>(p.items)[tid.y];
    if (p.level >= item.depth_count) { return; }
    uint* depths = (uint*)item.depths;
    const uint depth = item.depth_count - 1u - p.level;
    const uint node = depths[depth] + tid.x;
    if (node >= depths[depth + 1u]) { return; }

    uint4* n = (uint4*)(item.blob + uint64_t(node) * 80u);
    const uint4 n0 = n[0];
    const uint4 n1 = n[1];
    const uint imask = n0.w >> 24;
    float3 lo[8];
    float3 hi[8];
    float3 node_lo = float3(3.0e38f);
    float3 node_hi = float3(-3.0e38f);
    for (uint s = 0u; s < 8u; s++)
    {
        const uint meta = ((s < 4u ? n1.z : n1.w) >> ((s & 3u) * 8u)) & 0xFFu;
        lo[s] = float3(3.0e38f);
        hi[s] = float3(-3.0e38f);
        if (meta == 0u) { continue; }
        if (((imask >> s) & 1u) != 0u)
        {
            const uint rank = countbits(imask & ((1u << s) - 1u));
            float4* box = (float4*)(item.boxes + uint64_t(n1.x + rank) * 32u);
            lo[s] = box[0].xyz;
            hi[s] = box[1].xyz;
        }
        else
        {
            const uint count = countbits(meta >> 5);
            const uint offset = meta & 31u;
            for (uint k = 0u; k < count; k++)
            {
                float4* tri = (float4*)(item.blob + uint64_t(n1.y + (offset + k) * 3u) * 16u);
                for (uint j = 0u; j < 3u; j++)
                {
                    lo[s] = min(lo[s], tri[j].xyz);
                    hi[s] = max(hi[s], tri[j].xyz);
                }
            }
        }
        node_lo = min(node_lo, lo[s]);
        node_hi = max(node_hi, hi[s]);
    }

    int3 e;
    float3 scale;
    for (uint k = 0u; k < 3u; k++)
    {
        e[k] = quant_exp(node_hi[k] - node_lo[k]);
        while (e[k] < 126 && node_lo[k] + 255.0f * exp2i(e[k]) < node_hi[k]) { e[k]++; }
        scale[k] = exp2i(e[k]);
    }
    // per axis: lo bytes of slots 0-3, 4-7, then hi bytes of slots 0-3, 4-7
    uint q[12] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (uint s = 0u; s < 8u; s++)
    {
        const uint shift = (s & 3u) * 8u;
        const uint word = s >> 2;
        for (uint k = 0u; k < 3u; k++)
        {
            // an empty slot: lo 255, hi 0
            const uint2 b = lo[s].x > hi[s].x ? uint2(255u, 0u) : quantize(node_lo[k], scale[k], lo[s][k], hi[s][k]);
            q[k * 2u + word] |= b.x << shift;
            q[6u + k * 2u + word] |= b.y << shift;
        }
    }
    n[0] = uint4(asuint(node_lo),
                 uint(e.x + 127) | uint(e.y + 127) << 8 | uint(e.z + 127) << 16 | imask << 24);
    n[2] = uint4(q[0], q[1], q[2], q[3]);
    n[3] = uint4(q[4], q[5], q[6], q[7]);
    n[4] = uint4(q[8], q[9], q[10], q[11]);
    float4* box = (float4*)(item.boxes + uint64_t(node) * 32u);
    box[0] = float4(node_lo, 0.0f);
    box[1] = float4(node_hi, 0.0f);
}
