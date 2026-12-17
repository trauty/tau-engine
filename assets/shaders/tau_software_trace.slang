// tau_trace's functions on devices without ray queries: the software top level and its parts' BVHs (bvh.h) in one
// loop; the node test and stack entries as tinybvh's traverse_cwbvh (Ylitie et al. 2017)
module tau_software_trace;

import tau_hit_record;

#include "tau/rhi/shader_shared.h"

// a candidate on a FORCE_NO_OPAQUE instance: kept or passed through
public interface IRayAlpha
{
    public bool accept(uint instance, uint prim, float2 bary);
}

// the ray in a level's space
struct WalkRay
{
    float3 o;
    float3 d;
    float3 rd;
    uint octinv4;
}

// a sign-kept reciprocal: d = 0 axes stay finite in the slab test
float safe_rcp(float x) { return abs(x) > 1e-30f ? 1.0f / x : (x < 0.0f ? -1e30f : 1e30f); }

WalkRay walk_ray(float3 o, float3 d)
{
    WalkRay r;
    r.o = o;
    r.d = d;
    r.rd = float3(safe_rcp(d.x), safe_rcp(d.y), safe_rcp(d.z));
    const uint octant = (r.rd.x < 0.0f ? 4u : 0u) | (r.rd.y < 0.0f ? 2u : 0u) | (r.rd.z < 0.0f ? 1u : 0u);
    r.octinv4 = (7u - octant) * 0x01010101u;
    return r;
}

// Moller-Trumbore; bary: v1, v2's weights; front: the counter-clockwise side
bool ray_triangle(WalkRay r, float3 v0, float3 v1, float3 v2, float tmin, float tmax, out float t, out float2 bary,
                  out bool front)
{
    t = 0.0f;
    bary = 0.0f;
    front = false;
    const float3 e1 = v1 - v0;
    const float3 e2 = v2 - v0;
    const float3 p = cross(r.d, e2);
    const float det = dot(e1, p);
    const float f = 1.0f / det;
    const float3 s = r.o - v0;
    const float u = f * dot(s, p);
    const float3 q = cross(s, e1);
    const float v = f * dot(r.d, q);
    if (!(u >= 0.0f && v >= 0.0f && u + v <= 1.0f)) { return false; }
    const float tt = f * dot(e2, q);
    if (!(tt >= tmin && tt < tmax)) { return false; }
    t = tt;
    bary = float2(u, v);
    front = det > 0.0f;
    return true;
}

// 4 quantized bounds as floats in [1, 2): the node test's scale 256, bias 1
float4 unpack_q8x4(uint w)
{
    const uint m = 0x007F8000u;
    const uint b = 0x3F800000u;
    return asfloat((uint4(w << 15, w << 7, w >> 1, w >> 9) & m) | b);
}

// 4 slots' slab tests: their hit bits, nodes at 24 + slot ^ octant, leaf elements at their offsets
uint child_hits(uint meta4, uint octinv4, float4 lox, float4 hix, float4 loy, float4 hiy, float4 loz, float4 hiz,
                float3 idir, float3 orig, float tmin, float tmax)
{
    const uint inner4 = (meta4 & (meta4 << 1)) & 0x10101010u;
    const uint inner_mask4 = (inner4 << 4) - (inner4 >> 4);
    const uint bit_index4 = (meta4 ^ (octinv4 & inner_mask4)) & 0x1F1F1F1Fu;
    const uint child_bits4 = (meta4 >> 5) & 0x07070707u;
    const float4 t0 = max(max(max(mad(lox, idir.x, orig.x), mad(loy, idir.y, orig.y)), mad(loz, idir.z, orig.z)), tmin);
    const float4 t1 = min(min(min(mad(hix, idir.x, orig.x), mad(hiy, idir.y, orig.y)), mad(hiz, idir.z, orig.z)), tmax);
    uint hits = 0u;
    [unroll]
    for (uint i = 0u; i < 4u; i++)
    {
        if (t0[i] <= t1[i]) { hits |= ((child_bits4 >> (i * 8u)) & 255u) << ((bit_index4 >> (i * 8u)) & 31u); }
    }
    return hits;
}

// one stack for every walk a kernel inlines (walks never nest): a stack per call site cost a 128 B array each
static uint g_walk_stack[TAU_BVH_STACK];

// ANY: the first accepted hit ends the walk; hit.t enters as tmax, leaves the accepted hit's
// groups: x the first child node / element block, y node hits << 24 | the node's internal-slot mask, or element hits
bool walk<let ANY : int, A : IRayAlpha>(uint64_t root, float3 origin, float3 dir, float tmin, uint mask, A alpha,
                                        inout TraceHit hit)
{
    uint sp = 0u;
    WalkRay r = walk_ray(origin, dir);
    uint64_t blob = root;
    // the top level's place while a part is walked
    bool in_part = false;
    uint part_sp = 0u;
    uint2 top_ngroup = uint2(0u);
    uint2 top_tgroup = uint2(0u);
    uint top_parent = 0u;
    uint slot = 0u;
    uint flags = 0u;
    bool found = false;
    uint2 ngroup = uint2(0u, 0x80000000u);
    uint2 tgroup = uint2(0u);
    uint parent = 0u;
    for (;;)
    {
        // back from a part: the top level's remaining instances first
        if (tgroup.y == 0u && ngroup.y > 0x00FFFFFFu)
        {
            const uint imask = ngroup.y;
            const uint bit = firstbithigh(ngroup.y);
            ngroup.y &= ~(1u << bit);
            if (ngroup.y > 0x00FFFFFFu && sp < TAU_BVH_STACK) { g_walk_stack[sp++] = (parent << 8) | (ngroup.y >> 24); }
            const uint slot_index = (bit - 24u) ^ (r.octinv4 & 255u);
            const uint node = ngroup.x + countbits(imask & ~(0xFFFFFFFFu << slot_index));
            uint4* n = (uint4*)(blob + uint64_t(node) * 80u);
            const uint4 n0 = n[0];
            const uint4 n1 = n[1];
            const uint4 n2 = n[2];
            const uint4 n3 = n[3];
            const uint4 n4 = n[4];
            const float3 rds = r.rd * 256.0f;
            const float3 scale = float3(asfloat((n0.w & 255u) << 23), asfloat(((n0.w >> 8) & 255u) << 23),
                                        asfloat(((n0.w >> 16) & 255u) << 23));
            const float3 idir = scale * rds;
            const float3 orig = (asfloat(n0.xyz) - r.o) * r.rd - idir;
            const bool nx = r.rd.x < 0.0f;
            const bool ny = r.rd.y < 0.0f;
            const bool nz = r.rd.z < 0.0f;
            uint hits = child_hits(n1.z, r.octinv4, unpack_q8x4(nx ? n3.z : n2.x), unpack_q8x4(nx ? n2.x : n3.z),
                                   unpack_q8x4(ny ? n4.x : n2.z), unpack_q8x4(ny ? n2.z : n4.x),
                                   unpack_q8x4(nz ? n4.z : n3.x), unpack_q8x4(nz ? n3.x : n4.z), idir, orig, tmin,
                                   hit.t);
            hits |= child_hits(n1.w, r.octinv4, unpack_q8x4(nx ? n3.w : n2.y), unpack_q8x4(nx ? n2.y : n3.w),
                               unpack_q8x4(ny ? n4.y : n2.w), unpack_q8x4(ny ? n2.w : n4.y),
                               unpack_q8x4(nz ? n4.w : n3.y), unpack_q8x4(nz ? n3.y : n4.w), idir, orig, tmin, hit.t);
            parent = node;
            ngroup = uint2(n1.x, (hits & 0xFF000000u) | (n0.w >> 24));
            tgroup = uint2(n1.y, hits & 0x00FFFFFFu);
        }
        while (tgroup.y != 0u)
        {
            const uint k = firstbithigh(tgroup.y);
            tgroup.y &= ~(1u << k);
            if (in_part)
            {
                float4* tri = (float4*)(blob + uint64_t(tgroup.x + k * 3u) * 16u);
                const float4 v0 = tri[0];
                float t;
                float2 bary;
                bool front;
                if (!ray_triangle(r, v0.xyz, tri[1].xyz, tri[2].xyz, tmin, hit.t, t, bary, front)) { continue; }
                const uint prim = asuint(v0.w);
                if ((flags & TAU_BVH_FORCE_NO_OPAQUE) != 0u && !alpha.accept(slot, prim, bary)) { continue; }
                hit.t = t;
                hit.instance = slot;
                hit.prim = prim;
                hit.bary = bary;
                hit.front_face = front;
                if (ANY != 0) { return true; }
                found = true;
                continue;
            }
            uint4* rec = (uint4*)(blob + uint64_t(tgroup.x + k * 4u) * 16u);
            const uint4 tail = rec[3];
            if ((tail.w & mask & 0xFFu) == 0u) { continue; }
            const float4 r0 = asfloat(rec[0]);
            const float4 r1 = asfloat(rec[1]);
            const float4 r2 = asfloat(rec[2]);
            top_ngroup = ngroup;
            top_tgroup = tgroup;
            top_parent = parent;
            part_sp = sp;
            slot = tail.z;
            flags = tail.w >> 8;
            blob = uint64_t(tail.x) | (uint64_t(tail.y) << 32);
            const float4 o4 = float4(origin, 1.0f);
            r = walk_ray(float3(dot(r0, o4), dot(r1, o4), dot(r2, o4)),
                         float3(dot(r0.xyz, dir), dot(r1.xyz, dir), dot(r2.xyz, dir)));
            in_part = true;
            ngroup = uint2(0u, 0x80000000u);
            tgroup = uint2(0u);
            parent = 0u;
        }
        if (ngroup.y <= 0x00FFFFFFu)
        {
            if (sp > (in_part ? part_sp : 0u))
            {
                const uint entry = g_walk_stack[--sp];
                parent = entry >> 8;
                uint4* n = (uint4*)(blob + uint64_t(parent) * 80u);
                ngroup = uint2(n[1].x, ((entry & 255u) << 24) | (n[0].w >> 24));
            }
            else if (in_part)
            {
                in_part = false;
                blob = root;
                r = walk_ray(origin, dir);
                ngroup = top_ngroup;
                tgroup = top_tgroup;
                parent = top_parent;
            }
            else { break; }
        }
    }
    return found;
}

public bool software_trace_closest<A : IRayAlpha>(uint64_t root, float3 origin, float3 dir, float tmin, float tmax,
                                                  uint mask, A alpha, inout TraceHit hit)
{
    hit.t = tmax;
    return walk<0, A>(root, origin, dir, tmin, mask, alpha, hit);
}

public bool software_trace_visible<A : IRayAlpha>(uint64_t root, float3 origin, float3 dir, float tmax, uint mask,
                                                  A alpha)
{
    TraceHit hit = { tmax, TAU_INSTANCE_NONE, 0u, float2(0.0f), true };
    return !walk<1, A>(root, origin, dir, 0.0f, mask, alpha, hit);
}

public bool software_trace_occluder<A : IRayAlpha>(uint64_t root, float3 origin, float3 dir, float tmax, uint mask,
                                                   A alpha, inout float t)
{
    TraceHit hit = { tmax, TAU_INSTANCE_NONE, 0u, float2(0.0f), true };
    const bool any = walk<1, A>(root, origin, dir, 0.0f, mask, alpha, hit);
    t = hit.t;
    return any;
}
