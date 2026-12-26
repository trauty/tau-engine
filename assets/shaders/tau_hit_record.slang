// a ray's closest hit and its packed record (the GI's hit records): no material code, so passes that only read
// records stay out of the class passes
module tau_hit_record;

#include "tau/rhi/shader_shared.h"

// the closest hit along a ray through the world's scene; instance is the instance slot, prim the triangle in its part
public struct TraceHit
{
    public float t;
    public uint instance;
    public uint prim;
    public float2 bary;
    public bool front_face;
    // the triangle's world normal, its winding's side, unnormalized; 0: not known here (hit_geo_normal finds it)
    public float3 ng;
}

// outside: hit_from_outside
public uint4 pack_hit(TraceHit h, bool hit, bool outside)
{
    if (!hit) { return uint4(0u, 0u, 0u, asuint(-1.0f)); }
    const uint flags = h.front_face ? TAU_GI_HIT_FRONT_FACE : (outside ? TAU_GI_HIT_DOUBLE_SIDED : 0u);
    return uint4((h.instance & 0xFFFFFFu) | ((h.prim >> 24) << 24), (h.prim & 0xFFFFFFu) | (flags << 24),
                 packHalf2x16(h.bary), asuint(h.t));
}

// false: a miss
public bool unpack_hit(uint4 r, out TraceHit h)
{
    h.t = asfloat(r.w);
    h.instance = r.x & 0xFFFFFFu;
    h.prim = ((r.x >> 24) << 24) | (r.y & 0xFFFFFFu);
    h.bary = unpackHalf2x16ToFloat(r.z);
    h.front_face = ((r.y >> 24) & TAU_GI_HIT_FRONT_FACE) != 0u;
    h.ng = 0.0f;
    return h.t >= 0.0f;
}

// a hit record's hit_from_outside
public bool record_outside(uint4 r) { return ((r.y >> 24) & (TAU_GI_HIT_FRONT_FACE | TAU_GI_HIT_DOUBLE_SIDED)) != 0u; }
