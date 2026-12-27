// the GI's probe sets: the cascades' toroidal addressing, the local volumes' grids, ray directions, this frame's
// traced sets and hit records
module tau_probes;

import tau_gbuffer;
import tau_globals;
import tau_noise;
__exported import tau_hit_record;

#include "tau/rhi/shader_shared.h"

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

// direction i of the R2 sequence over the sphere: any run of it is spread evenly, one update's rays as well as all that
// a probe's mean holds
public float3 probe_ray_dir(uint i)
{
    const uint2 u = r2(i);
    const float z = 1.0f - 2.0f * unorm32(u.x);
    const float phi = 2.0f * PI * unorm32(u.y);
    const float r = sqrt(saturate(1.0f - z * z));
    return float3(cos(phi) * r, sin(phi) * r, z);
}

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

public float3 traced_ray_dir(GiData* gi, uint k, uint ray)
{
    const uint first = traced_is_volume(gi, k) ? gi_volume(gi, gi.volume_traced).first_ray
                                               : gi.cascades[gi.trace_sets[k]].first_ray;
    return probe_ray_dir(first + ray);
}

// a probe traced this frame: its index = its set k x TAU_GI_PROBES_PER_CASCADE + its slot
public uint traced_set_of(uint probe) { return probe / TAU_GI_PROBES_PER_CASCADE; }

public uint4* hit_records(GiData* gi) { return (uint4*)gi.hits; }

// a shading job's hit record and its ray's direction; job: probe << TAU_GI_JOB_RAY_BITS | ray, or a screen ray's
// (TAU_GI_WANTED_JOBS)
public uint4 job_record(GiData* gi, uint job)
{
    if (job >= TAU_GI_WANTED_JOBS) { return ((uint4*)gi.wanted_hits)[job - TAU_GI_WANTED_JOBS]; }
    return hit_records(gi)[(job >> TAU_GI_JOB_RAY_BITS) * gi.rays + (job & TAU_GI_JOB_RAY_MASK)];
}

public uint* wanted_dirs(GiData* gi) { return (uint*)(gi.wanted_hits + uint64_t(gi.wanted_count) * 16u); }

// never 0
public uint wanted_pack_dir(float3 dir) { return max(packSnorm2x16(oct_encode(dir)), 1u); }
public float3 wanted_dir(uint v) { return oct_decode(unpackSnorm2x16ToFloat(v)); }

public float3 job_dir(GiData* gi, uint job)
{
    if (job >= TAU_GI_WANTED_JOBS) { return wanted_dir(wanted_dirs(gi)[job - TAU_GI_WANTED_JOBS]); }
    return traced_ray_dir(gi, traced_set_of(job >> TAU_GI_JOB_RAY_BITS), job & TAU_GI_JOB_RAY_MASK);
}

// updates since the probe was exposed, to 15
public uint probe_updates(uint state) { return state >> TAU_GI_PROBE_UPDATES_SHIFT & 15u; }
