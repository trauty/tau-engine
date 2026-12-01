// the GI's probe cascades: toroidal addressing, ray directions, this frame's hit records
module tau_probes;

import tau_globals;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

public GiData* gi_data() { return (GiData*)globals.gi; }

// the boost weight of the strongest change region holding pos (grown by margin), 0 outside them all
public float region_weight(GiData* gi, float3 pos, float margin)
{
    float w = 0.0f;
    for (uint i = 0; i < gi.region_count; ++i)
    {
        const float4 lo = gi.region_lo[i];
        const float4 hi = gi.region_hi[i];
        if (all(pos >= lo.xyz - margin) && all(pos <= hi.xyz + margin)) { w = max(w, lo.w); }
    }
    return w;
}

// a region holding pos changed after the cache frame `frame`: an entry shaded before that is due at once
public bool region_changed_after(GiData* gi, float3 pos, uint frame)
{
    for (uint i = 0; i < gi.region_count; ++i)
    {
        const float4 lo = gi.region_lo[i];
        const float4 hi = gi.region_hi[i];
        if (all(pos >= lo.xyz) && all(pos <= hi.xyz) && asuint(hi.w) > frame) { return true; }
    }
    return false;
}

// floor division instead of %: % of a negative int behaved like an unsigned remainder on one driver (-5 % 24 = 11);
// exact for |a| < 2^24
public int3 positive_mod(int3 a, int m) { return a - m * int3(floor(float3(a) / float(m))); }

// the slot (0..DIM-1 per axis) of the probe with integer world coordinate w
public uint3 probe_slot_from_world(int3 w) { return uint3(positive_mod(w, TAU_GI_PROBE_DIM)); }

// the integer world coordinate of the probe in `slot` of a window starting at origin
public int3 probe_world_from_slot(int3 origin, uint3 slot)
{ return origin + positive_mod(int3(slot) - origin, TAU_GI_PROBE_DIM); }

public uint probe_slot_index(uint3 slot)
{ return (slot.z * uint(TAU_GI_PROBE_DIM) + slot.y) * uint(TAU_GI_PROBE_DIM) + slot.x; }

public uint3 probe_slot_coords(uint index)
{
    const uint dim = uint(TAU_GI_PROBE_DIM);
    return uint3(index % dim, (index / dim) % dim, index / (dim * dim));
}

// cascade-major: probe_state's index
public uint probe_global(uint cascade, uint slot) { return cascade * TAU_GI_PROBES_PER_CASCADE + slot; }

public float3 probe_position(GiCascade c, int3 world) { return (float3(world) + 0.5f) * c.spacing; }

public float3 probe_slot_position(GiCascade c, uint slot)
{ return probe_position(c, probe_world_from_slot(c.origin, probe_slot_coords(slot))); }

// spherical Fibonacci direction i of n, turned by the cascade's rotation of its last update
public float3 probe_ray_dir(GiCascade c, uint i)
{
    const float n = float(c.rays);
    const float phi = 2.0f * PI * frac(float(i) * 0.6180339887f);
    const float cos_theta = 1.0f - (2.0f * float(i) + 1.0f) / n;
    const float sin_theta = sqrt(saturate(1.0f - cos_theta * cos_theta));
    const float3 d = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    return float3(dot(c.rotation[0].xyz, d), dot(c.rotation[1].xyz, d), dot(c.rotation[2].xyz, d));
}

public uint4 pack_hit(TraceHit h, bool hit)
{
    if (!hit) { return uint4(0u, 0u, 0u, asuint(-1.0f)); }
    const uint flags = h.front_face ? TAU_GI_HIT_FRONT_FACE : 0u;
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
    return h.t >= 0.0f;
}

// a probe traced this frame: k-th traced set's slot (its index probe = k x per-cascade probes + slot)
public uint traced_cascade(GiData* gi, uint probe) { return gi.trace_sets[probe / TAU_GI_PROBES_PER_CASCADE]; }

public uint4* hit_records(GiData* gi) { return (uint4*)gi.hits; }
