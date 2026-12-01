// the GI's probe passes (gi.h): the world data's rescale, the scrolled-in probes' reset, the probe rays with their
// cache requests, the probes' update from them, the irradiance query
import tau_globals;
import tau_irradiance;
import tau_probes;
import tau_radiance_cache;
import tau_rgb9e5;
import tau_sky;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// the world exposure stepped by 2^pc.custom_data (signed): a power of two only moves RGB9E5's shared exponent, exact
// unless a value leaves its range
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_rescale_atlas(uint3 tid: SV_DispatchThreadID)
{
    if (any(tid.xy >= uint2(TAU_GI_ATLAS_WIDTH, TAU_GI_ATLAS_HEIGHT))) { return; }
    GiData* gi = gi_data();
    RWTexture2D<uint> atlas = getStorageImageUint(gi.irr_storage);
    const uint v = atlas[tid.xy];
    if (v != 0u) { atlas[tid.xy] = pack_rgb9e5(unpack_rgb9e5(v) * exp2(float(int(pc.custom_data)))); }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi_rescale_cache(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= TAU_GI_CACHE_ENTRIES) { return; }
    uint* radiance = (uint*)gi_data().cache + tid.x * 4u + 1u;
    const uint v = *radiance;
    if (v != 0u) { *radiance = pack_rgb9e5(unpack_rgb9e5(v) * exp2(float(int(pc.custom_data)))); }
}

// a probe whose slot now maps to a world coordinate outside last frame's window was just exposed: no history
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi_probe_reset(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint g = tid.x;
    if (g >= TAU_GI_CASCADES * TAU_GI_PROBES_PER_CASCADE) { return; }
    const uint cascade = g / TAU_GI_PROBES_PER_CASCADE;
    const int3 origin = gi.cascades[cascade].origin;
    const int3 prev = gi.prev_origin[cascade].xyz;
    if (all(origin == prev)) { return; }
    const int3 w = probe_world_from_slot(origin, probe_slot_coords(g % TAU_GI_PROBES_PER_CASCADE));
    if (any(w < prev) || any(w >= prev + TAU_GI_PROBE_DIM)) { ((uint*)gi.probe_state)[g] = 0u; }
}

// a thread per ray of the traced set pc.custom_data: its hit record, and front-face hits into the cache (back faces:
// the probe sits inside geometry)
[shader("compute")]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_probe_trace(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint rays = gi.rays;
    const uint slot = tid.x / rays;
    const uint ray = tid.x % rays;
    if (slot >= TAU_GI_PROBES_PER_CASCADE) { return; }

    const uint cascade = gi.trace_sets[k];
    const uint g = probe_global(cascade, slot);
    uint* state = (uint*)gi.probe_state;
    // inside geometry: no rays until its cascade scrolls
    if ((state[g] & TAU_GI_PROBE_BURIED) != 0u) { return; }
    const GiCascade c = gi.cascades[cascade];
    const float3 origin = probe_slot_position(c, slot);
    const float3 dir = probe_ray_dir(c, ray);

    TraceHit hit;
    const bool any_hit = trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    const uint probe = k * TAU_GI_PROBES_PER_CASCADE + slot;
    hit_records(gi)[probe * rays + ray] = pack_hit(hit, any_hit);
    if (any_hit && hit.front_face)
    {
        float3 n = hit_geo_normal(hit);
        if (dot(n, dir) > 0.0f) { n = -n; }
        const uint cls = hit_row(hit.instance).material_class;
        const uint bin = cls < TAU_MATERIAL_CLASS_MAX && (gi.class_bins >> cls & 1u) != 0u ? cls : TAU_GI_PLAIN_BIN;
        cache_insert_and_request(gi, origin + dir * hit.t, n, (probe << 6) | ray, bin);
    }
    // updates since the probe was exposed
    if (ray == 0u) { state[g] = min(state[g] + 1u, 0xFFFFu); }
}

static const uint TEXELS = TAU_GI_PROBE_OCT * TAU_GI_PROBE_OCT;
groupshared float3 gs_radiance[TAU_GI_PROBE_MAX_RAYS];
groupshared float3 gs_dir[TAU_GI_PROBE_MAX_RAYS];
groupshared float gs_dist[TAU_GI_PROBE_MAX_RAYS];
// 0: a cache miss, left out of the irradiance
groupshared float gs_valid[TAU_GI_PROBE_MAX_RAYS];
groupshared float3 gs_irr[TEXELS];
groupshared float2 gs_vis[TEXELS];
groupshared uint gs_moving;
// rays whose hit lies in a change region
groupshared uint gs_changed;
groupshared uint gs_back;

// a perimeter texel of a tile -> the interior texel it mirrors
uint2 border_source(int2 t)
{
    const int oct = int(TAU_GI_PROBE_OCT);
    int2 s = t - 1;
    if (s.x < 0) { s = int2(0, oct - 1 - s.y); }
    if (s.x >= oct) { s = int2(oct - 1, oct - 1 - s.y); }
    if (s.y < 0) { s = int2(oct - 1 - s.x, 0); }
    if (s.y >= oct) { s = int2(oct - 1 - s.x, oct - 1); }
    return uint2(s);
}

// a group per probe of the traced set pc.custom_data, a thread per octahedral texel: the rays (the cache at front-face
// hits, the sky on a miss, black at back faces) into cosine-weighted irradiance and the mean distance and its square,
// blended into the atlas; the border from groupshared. More than a quarter of the rays on back faces: buried
[shader("compute")]
[numthreads(TAU_GI_PROBE_OCT, TAU_GI_PROBE_OCT, 1)]
void cs_gi_probe_update(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID, uint index: SV_GroupIndex)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint slot = gid.x;
    const uint cascade = gi.trace_sets[k];
    const uint g = probe_global(cascade, slot);
    uint* state = (uint*)gi.probe_state;
    // one probe per group: uniform
    if ((state[g] & TAU_GI_PROBE_BURIED) != 0u) { return; }
    const GiCascade c = gi.cascades[cascade];
    const uint rays = gi.rays;
    const float max_d = c.spacing * TAU_GI_PROBE_VIS_MAX_SPACINGS;
    const float3 origin = probe_slot_position(c, slot);
    const float world_exposure = gi_world_exposure(gi);

    if (index == 0u)
    {
        gs_moving = 0u;
        gs_changed = 0u;
        gs_back = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (index < rays)
    {
        const float3 dir = probe_ray_dir(c, index);
        TraceHit h;
        const bool hit = unpack_hit(hit_records(gi)[(k * TAU_GI_PROBES_PER_CASCADE + slot) * rays + index], h);
        float3 radiance = 0.0f;
        float dist;
        float valid = 1.0f;
        if (!hit)
        {
            // over the ray's share of the sphere
            radiance = sky_radiance(dir, sqrt(12.5663706f / float(rays))) * world_exposure;
            dist = max_d;
        }
        else if (!h.front_face)
        {
            // inside geometry: black, the visibility pulled in
            dist = h.t * 0.2f;
            InterlockedAdd(gs_back, 1u);
        }
        else
        {
            float3 n = hit_geo_normal(h);
            if (dot(n, dir) > 0.0f) { n = -n; }
            uint entry;
            const float3 hit_pos = origin + dir * h.t;
            valid = cache_lookup(gi, hit_pos, n, radiance, entry) ? 1.0f : 0.0f;
            dist = h.t;
            const Instance inst = getBufferAs<Instance>(globals.instances)[h.instance];
            if ((inst.flags & TAU_INSTANCE_MOVING) != 0u) { InterlockedOr(gs_moving, 1u); }
            if (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f) { InterlockedAdd(gs_changed, 1u); }
        }
        gs_radiance[index] = radiance;
        gs_dir[index] = dir;
        gs_dist[index] = min(dist, max_d);
        gs_valid[index] = valid;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gs_back * 4u > rays)
    {
        if (index == 0u) { state[g] |= TAU_GI_PROBE_BURIED; }
        return;
    }

    const float3 n_t = probe_texel_dir(gtid.xy);
    float3 irr = 0.0f;
    float irr_w = 0.0f;
    float2 vis = 0.0f;
    float vis_w = 0.0f;
    for (uint r = 0; r < rays; ++r)
    {
        const float cosv = dot(n_t, gs_dir[r]);
        if (cosv <= 0.0f) { continue; }
        irr += gs_radiance[r] * (cosv * gs_valid[r]);
        irr_w += cosv * gs_valid[r];
        const float wv = pow(cosv, 50.0f);
        vis += float2(gs_dist[r], gs_dist[r] * gs_dist[r]) * wv;
        vis_w += wv;
    }

    RWTexture2D<uint> irr_atlas = getStorageImageUint(gi.irr_storage);
    RWTexture2D<float4> vis_atlas = getStorageImage(gi.vis_storage);
    const uint2 tile = probe_tile_origin(cascade, slot);
    const uint2 p = tile + 1u + gtid.xy;
    // the trace counted this update: 1 on the first, a full replace
    const uint history = max(state[g], 1u);
    // the hysteresis is per cascade-0 update: cascades updated less often blend more per update (the same time
    // constant in frames)
    const float h_eff = pow(gi.probe_hysteresis, max(float(c.update_interval), 1.0f) * 0.5f);
    float alpha = max(1.0f - h_eff, 1.0f / float(history));
    // a moving object in view: follow it
    if (gs_moving != 0u) { alpha = max(alpha, 0.5f); }
    // a change in view (a quarter of the rays: fully) or around the probe: follow it as much
    float follow = saturate(4.0f * float(gs_changed) / float(max(rays, 1u)));
    if (gi.region_count > 0u) { follow = max(follow, region_weight(gi, origin, c.spacing)); }
    alpha = max(alpha, lerp(alpha, 0.5f, follow));
    const float3 old_irr = unpack_rgb9e5(irr_atlas[p]);
    const float2 old_vis = vis_atlas[p].rg;
    float3 new_irr = irr_w > 1e-4f ? lerp(old_irr, irr / irr_w, alpha) : old_irr;
    const float2 new_vis = vis_w > 1e-6f ? lerp(old_vis, vis / vis_w, alpha) : old_vis;
    if (any(isnan(new_irr))) { new_irr = 0.0f; }
    irr_atlas[p] = pack_rgb9e5(new_irr);
    vis_atlas[p] = float4(new_vis, 0.0f, 0.0f);
    gs_irr[index] = new_irr;
    gs_vis[index] = new_vis;
    GroupMemoryBarrierWithGroupSync();

    // the 36 border texels
    const uint tile_dim = TAU_GI_PROBE_TILE;
    if (index < 4u * (tile_dim - 1u))
    {
        int2 t;
        if (index < tile_dim) { t = int2(index, 0); }
        else if (index < 2u * tile_dim) { t = int2(index - tile_dim, tile_dim - 1u); }
        else if (index < 2u * tile_dim + TAU_GI_PROBE_OCT) { t = int2(0, index - 2u * tile_dim + 1u); }
        else
        {
            t = int2(tile_dim - 1u, index - 2u * tile_dim - TAU_GI_PROBE_OCT + 1u);
        }
        const uint2 s = border_source(t);
        const uint src = s.y * TAU_GI_PROBE_OCT + s.x;
        irr_atlas[tile + uint2(t)] = pack_rgb9e5(gs_irr[src]);
        vis_atlas[tile + uint2(t)] = float4(gs_vis[src], 0.0f, 0.0f);
    }
}

// gi::query: pc.object_buffer's (position, normal) float4 pairs -> pc.material_buffer's (irradiance E / pi
// pre-exposed, the finest cascade holding the point); the view vector is the normal
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi_probe_query(uint3 tid: SV_DispatchThreadID)
{
    if (tid.x >= pc.custom_data) { return; }
    GiData* gi = gi_data();
    const float3 pos = ((float4*)pc.object_buffer)[tid.x * 2u].xyz;
    const float3 n = ((float4*)pc.object_buffer)[tid.x * 2u + 1u].xyz;
    const float3 e = sample_irradiance(gi, pos, n, n) / gi_world_exposure(gi) * globals.exposure;
    ((float4*)pc.material_buffer)[tid.x] = float4(e, float(finest_cascade(gi, pos)));
}
