// the GI's probe sets: the cascades' toroidal addressing, the local volumes' grids, ray directions, this frame's
// traced sets and hit records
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

// spherical Fibonacci direction i of rays, turned by rotation (rows)
public float3 fibonacci_ray_dir(float4 rotation[3], uint rays, uint i)
{
    const float n = float(rays);
    const float phi = 2.0f * PI * frac(float(i) * 0.6180339887f);
    const float cos_theta = 1.0f - (2.0f * float(i) + 1.0f) / n;
    const float sin_theta = sqrt(saturate(1.0f - cos_theta * cos_theta));
    const float3 d = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    return float3(dot(rotation[0].xyz, d), dot(rotation[1].xyz, d), dot(rotation[2].xyz, d));
}

// direction i, turned by the cascade's rotation of its last update
public float3 probe_ray_dir(GiCascade c, uint i) { return fibonacci_ray_dir(c.rotation, c.rays, i); }

public GiVolume* gi_volume(GiData* gi, uint v) { return (GiVolume*)gi.volumes + v; }

public uint volume_probe_count(uint3 dims) { return dims.x * dims.y * dims.z; }

public uint3 volume_slot_coords(uint3 dims, uint slot)
{ return uint3(slot % dims.x, (slot / dims.x) % dims.y, slot / (dims.x * dims.y)); }

public uint volume_slot_index(uint3 dims, uint3 c) { return (c.z * dims.y + c.y) * dims.x + c.x; }

public float3 volume_to_grid(GiVolume* v, float3 p)
{
    const float4 h = float4(p, 1.0f);
    return float3(dot(v.world_to_grid[0], h), dot(v.world_to_grid[1], h), dot(v.world_to_grid[2], h));
}

public float3 volume_to_world(GiVolume* v, float3 g)
{
    const float4 h = float4(g, 1.0f);
    return float3(dot(v.grid_to_world[0], h), dot(v.grid_to_world[1], h), dot(v.grid_to_world[2], h));
}

public float3 volume_probe_position(GiVolume* v, uint slot)
{ return volume_to_world(v, float3(volume_slot_coords(v.dims, slot)) + 0.5f); }

// a volume's atlas in texels
public uint2 volume_atlas_size(uint3 dims)
{
    const uint n = volume_probe_count(dims);
    return uint2(min(n, TAU_GI_VOLUME_TILES_X), (n + TAU_GI_VOLUME_TILES_X - 1u) / TAU_GI_VOLUME_TILES_X) *
           TAU_GI_PROBE_TILE;
}

// a volume probe's tile, its top-left texel
public uint2 volume_tile_origin(uint slot)
{ return uint2(slot % TAU_GI_VOLUME_TILES_X, slot / TAU_GI_VOLUME_TILES_X) * TAU_GI_PROBE_TILE; }

// this frame's traced set k: a cascade (k < trace_count), or the traced volume (k == trace_count)
public bool traced_is_volume(GiData* gi, uint k) { return k >= gi.trace_count; }

public uint traced_set_probes(GiData* gi, uint k)
{
    return traced_is_volume(gi, k) ? volume_probe_count(gi_volume(gi, gi.volume_traced).dims)
                                   : TAU_GI_PROBES_PER_CASCADE;
}

public uint* traced_state(GiData* gi, uint k, uint slot)
{
    if (traced_is_volume(gi, k)) { return (uint*)gi_volume(gi, gi.volume_traced).state + slot; }
    return (uint*)gi.probe_state + probe_global(gi.trace_sets[k], slot);
}

public float3 traced_position(GiData* gi, uint k, uint slot)
{
    if (traced_is_volume(gi, k)) { return volume_probe_position(gi_volume(gi, gi.volume_traced), slot); }
    return probe_slot_position(gi.cascades[gi.trace_sets[k]], slot);
}

public float traced_spacing(GiData* gi, uint k)
{ return traced_is_volume(gi, k) ? gi_volume(gi, gi.volume_traced).spacing : gi.cascades[gi.trace_sets[k]].spacing; }

// frames between the set's updates
public uint traced_interval(GiData* gi, uint k)
{
    return traced_is_volume(gi, k) ? gi_volume(gi, gi.volume_traced).update_interval
                                   : gi.cascades[gi.trace_sets[k]].update_interval;
}

public float3 traced_ray_dir(GiData* gi, uint k, uint ray)
{
    if (traced_is_volume(gi, k)) { return fibonacci_ray_dir(gi_volume(gi, gi.volume_traced).rotation, gi.rays, ray); }
    return probe_ray_dir(gi.cascades[gi.trace_sets[k]], ray);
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
    return h.t >= 0.0f;
}

// a hit record's hit_from_outside
public bool record_outside(uint4 r) { return ((r.y >> 24) & (TAU_GI_HIT_FRONT_FACE | TAU_GI_HIT_DOUBLE_SIDED)) != 0u; }

// a probe traced this frame: its index = its set k x TAU_GI_PROBES_PER_CASCADE + its slot
public uint traced_set_of(uint probe) { return probe / TAU_GI_PROBES_PER_CASCADE; }

public uint4* hit_records(GiData* gi) { return (uint4*)gi.hits; }
