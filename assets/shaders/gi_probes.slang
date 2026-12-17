// the GI's probe passes (gi.h): the world data's rescale, the scrolled-in probes' reset, the probe rays with their
// cache requests, the probes' update from them (the traced cascades and volume), the irradiance query
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_probes;
import tau_radiance_cache;
import tau_rgb9e5;
import tau_sampling;
import tau_sky;
import tau_tier;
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

// a local volume's atlas (volume pc.texture_id)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_rescale_volume(uint3 tid: SV_DispatchThreadID)
{
    GiVolume* v = gi_volume(gi_data(), pc.texture_id);
    if (any(tid.xy >= volume_atlas_size(v.dims))) { return; }
    RWTexture2D<uint> atlas = getStorageImageUint(v.irr_storage);
    const uint value = atlas[tid.xy];
    if (value != 0u) { atlas[tid.xy] = pack_rgb9e5(unpack_rgb9e5(value) * exp2(float(int(pc.custom_data)))); }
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

// a buried probe a change region holds is tested again (what buried it may have gone)
bool retest_buried(GiData* gi, float3 origin, float spacing)
{ return gi.region_count > 0u && region_weight(gi, origin, spacing) > 0.0f; }

// a thread per ray of the traced set pc.custom_data (a cascade, or the traced volume): its hit record, and hits from
// outside into the cache (hit_from_outside)
[shader("compute")]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_probe_trace(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint rays = gi.rays;
    // compat: ray-major, a warp's rays parallel from neighbouring probes (the software walk's coherence)
    const uint probes = TAU_SOFTWARE_RAYS ? max(traced_set_probes(gi, k), 1u) : 1u;
    const uint slot = TAU_SOFTWARE_RAYS ? tid.x % probes : tid.x / rays;
    const uint ray = TAU_SOFTWARE_RAYS ? tid.x / probes : tid.x % rays;
    if (TAU_SOFTWARE_RAYS ? ray >= rays : slot >= traced_set_probes(gi, k)) { return; }

    uint* state = traced_state(gi, k, slot);
    const float3 origin = traced_position(gi, k, slot);
    const uint ps = *state;
    // inside geometry: no rays until its cascade scrolls or a change region holds it; a re-test starts its history
    const bool buried = (ps & TAU_GI_PROBE_BURIED) != 0u;
    if (buried && !retest_buried(gi, origin, traced_spacing(gi, k))) { return; }
    const float3 dir = traced_ray_dir(gi, k, ray);

    TraceHit hit;
    const bool any_hit = trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    const uint probe = k * TAU_GI_PROBES_PER_CASCADE + slot;
    const bool outside = any_hit && hit_from_outside(hit);
    hit_records(gi)[probe * rays + ray] = pack_hit(hit, any_hit, outside);
    // compat: the cache requests and the state in probe order, as here (cs_gi_probe_insert)
    if (TAU_SOFTWARE_RAYS) { return; }
    if (outside)
    {
        float3 n = hit_geo_normal(hit);
        if (dot(n, dir) > 0.0f) { n = -n; }
        const uint cls = hit_row(hit.instance).material_class;
        const uint bin = cls < TAU_MATERIAL_CLASS_MAX && (gi.class_bins >> cls & 1u) != 0u ? cls : TAU_GI_PLAIN_BIN;
        cache_insert_and_request(gi, origin + dir * hit.t, n, (probe << TAU_GI_JOB_RAY_BITS) | ray, bin);
    }
    // updates since the probe was exposed
    if (ray == 0u) { *state = buried ? 1u : min(ps + 1u, 0xFFFFu); }
}

// compat: cs_gi_probe_trace's cache requests and probe state in its probe order (the cache's budget fills alike; in
// ray order probe_room's GI settled 2.8 % darker); the same steps as there, change both
[shader("compute")]
[SoftwareRaysOnly]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_probe_insert(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint rays = gi.rays;
    const uint slot = tid.x / rays;
    const uint ray = tid.x % rays;
    if (slot >= traced_set_probes(gi, k)) { return; }

    uint* state = traced_state(gi, k, slot);
    const float3 origin = traced_position(gi, k, slot);
    const uint ps = *state;
    const bool buried = (ps & TAU_GI_PROBE_BURIED) != 0u;
    if (buried && !retest_buried(gi, origin, traced_spacing(gi, k))) { return; }
    const float3 dir = traced_ray_dir(gi, k, ray);
    const uint probe = k * TAU_GI_PROBES_PER_CASCADE + slot;
    const uint4 record = hit_records(gi)[probe * rays + ray];
    TraceHit hit;
    unpack_hit(record, hit);
    if (record_outside(record))
    {
        float3 n = hit_geo_normal(hit);
        if (dot(n, dir) > 0.0f) { n = -n; }
        const uint cls = hit_row(hit.instance).material_class;
        const uint bin = cls < TAU_MATERIAL_CLASS_MAX && (gi.class_bins >> cls & 1u) != 0u ? cls : TAU_GI_PLAIN_BIN;
        cache_insert_and_request(gi, origin + dir * hit.t, n, (probe << TAU_GI_JOB_RAY_BITS) | ray, bin);
    }
    // updates since the probe was exposed
    if (ray == 0u) { *state = buried ? 1u : min(ps + 1u, 0xFFFFu); }
}

static const uint TEXELS = TAU_GI_PROBE_OCT * TAU_GI_PROBE_OCT;
groupshared float3 gs_radiance[TAU_GI_PROBE_MAX_RAYS];
groupshared float3 gs_dir[TAU_GI_PROBE_MAX_RAYS];
groupshared float gs_dist[TAU_GI_PROBE_MAX_RAYS];
// 0: a cache miss, left out of the irradiance
groupshared float gs_valid[TAU_GI_PROBE_MAX_RAYS];
// the hit's distance, TAU_FOG_FAR on a miss (the fog along it)
groupshared float gs_hit_t[TAU_GI_PROBE_MAX_RAYS];
// the stored irradiance (RGB9E5): the border copies it
groupshared uint gs_irr[TEXELS];
groupshared float2 gs_vis[TEXELS];
groupshared uint gs_moving;
// rays whose hit lies in a change region
groupshared uint gs_changed;
// rays on back faces: single-sided ones (inside geometry), any
groupshared uint gs_inside;
groupshared uint gs_back;
groupshared uint gs_missed;

// the probe's mean over its valid rays
float3 valid_mean(uint rays)
{
    float3 sum = 0.0f;
    float n = 0.0f;
    for (uint r = 0; r < rays; ++r)
    {
        sum += gs_radiance[r] * gs_valid[r];
        n += gs_valid[r];
    }
    return sum / max(n, 1.0f);
}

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

// a group per probe of the traced set pc.custom_data (a cascade, or the traced volume), a thread per octahedral
// texel: the rays (the cache at hits from outside, the sky on a miss, black inside geometry) into cosine-weighted
// irradiance and the mean distance and its square, blended into the atlas; the border from groupshared. Buried per
// TAU_GI_PROBE_BURIED. The first update replaces the slot's last probe: a texel no valid ray reached takes the probe's
// mean, a probe without a valid ray stays unexposed (state 0) until its next trace
[shader("compute")]
[numthreads(TAU_GI_PROBE_OCT, TAU_GI_PROBE_OCT, 1)]
void cs_gi_probe_update(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID, uint index: SV_GroupIndex)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint slot = gid.x;
    // one probe per group: uniform
    if (slot >= traced_set_probes(gi, k)) { return; }
    uint* state = traced_state(gi, k, slot);
    const uint ps = *state;
    if ((ps & TAU_GI_PROBE_BURIED) != 0u) { return; }
    // the trace counted this update: 1 on the first
    const uint history = max(ps, 1u);
    const uint rays = gi.rays;
    const float spacing = traced_spacing(gi, k);
    const float max_d = spacing * TAU_GI_PROBE_VIS_MAX_SPACINGS;
    const float3 origin = traced_position(gi, k, slot);
    const float world_exposure = gi_world_exposure(gi);

    if (index == 0u)
    {
        gs_moving = 0u;
        gs_changed = 0u;
        gs_inside = 0u;
        gs_back = 0u;
        gs_missed = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (index < rays)
    {
        const float3 dir = traced_ray_dir(gi, k, index);
        const uint4 record = hit_records(gi)[(k * TAU_GI_PROBES_PER_CASCADE + slot) * rays + index];
        TraceHit h;
        const bool hit = unpack_hit(record, h);
        float3 radiance = 0.0f;
        float dist;
        float valid = 1.0f;
        if (!hit)
        {
            // over the ray's share of the sphere
            radiance = sky_radiance(dir, sqrt(12.5663706f / float(rays))) * world_exposure;
            dist = max_d;
        }
        else if (!record_outside(record))
        {
            // inside geometry: black, the visibility pulled in
            dist = h.t * 0.2f;
            InterlockedAdd(gs_inside, 1u);
            InterlockedAdd(gs_back, 1u);
        }
        else
        {
            // a double-sided back face is lit, but many of them may enclose the probe
            if (!h.front_face) { InterlockedAdd(gs_back, 1u); }
            float3 n = hit_geo_normal(h);
            if (dot(n, dir) > 0.0f) { n = -n; }
            uint entry;
            const float3 hit_pos = origin + dir * h.t;
            valid = cache_lookup(gi, hit_pos, n, radiance, entry) ? 1.0f : 0.0f;
            if (valid == 0.0f) { InterlockedAdd(gs_missed, 1u); }
            dist = h.t;
            const Instance inst = getBufferAs<Instance>(globals.instances)[h.instance];
            if ((inst.flags & TAU_INSTANCE_MOVING) != 0u) { InterlockedOr(gs_moving, 1u); }
            if (gi.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f) { InterlockedAdd(gs_changed, 1u); }
        }
        gs_radiance[index] = radiance;
        gs_dir[index] = dir;
        gs_dist[index] = min(dist, max_d);
        gs_valid[index] = valid;
        gs_hit_t[index] = hit ? h.t : TAU_FOG_FAR;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gs_inside * 4u > rays || gs_back * 4u > rays * 3u)
    {
        if (index == 0u) { *state |= TAU_GI_PROBE_BURIED; }
        return;
    }
    // a first update without a valid ray (every hit a cache miss): readers keep skipping it
    if (history == 1u && gs_missed == rays)
    {
        if (index == 0u) { *state = 0u; }
        return;
    }

    // the fog: each ray's light attenuated along it and the medium's own light added, L T + J (1 - T), J the froxels'
    // source function at the ray's midpoint (last frame's), off the grid the medium's albedo x this probe's mean
    // incoming radiance (as if the fog along the ray were lit like the probe): the irradiance holds the fogged light
    // field, the fog's multiple scattering builds up through the probe <-> cache loop as the bounces do
    FogData* fog = fog_data();
    bool fog_rays = false;
    if (fog != nullptr) { fog_rays = (fog.flags & TAU_FOG_RAYS) != 0u; }
    if (fog_rays)
    {
        const FogMedium m = fog_medium(fog, origin);
        const float3 J = m.sigma_t > 1e-6f
                             ? (m.sigma_s / m.sigma_t) * valid_mean(rays) + m.emission * world_exposure / m.sigma_t
                             : 0.0f;
        GroupMemoryBarrierWithGroupSync();
        if (index < rays)
        {
            const float T = exp(-fog_optical_depth(fog, origin, gs_dir[index], gs_hit_t[index]));
            float3 Jr;
            if ((fog.flags & TAU_FOG_SOURCE_PREV) != 0u &&
                froxel_source(fog, origin + gs_dir[index] * min(0.5f * gs_hit_t[index], TAU_FOG_SOURCE_MAX), Jr))
            {
                Jr *= world_exposure / max(globals.prev_exposure, 1e-30f);
            }
            else { Jr = J; }
            gs_radiance[index] = gs_radiance[index] * T + Jr * (1.0f - T);
        }
        GroupMemoryBarrierWithGroupSync();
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

    uint irr_id = gi.irr_storage;
    uint vis_id = gi.vis_storage;
    uint2 tile;
    if (traced_is_volume(gi, k))
    {
        GiVolume* v = gi_volume(gi, gi.volume_traced);
        irr_id = v.irr_storage;
        vis_id = v.vis_storage;
        tile = volume_tile_origin(slot);
    }
    else
    {
        tile = probe_tile_origin(gi.trace_sets[k], slot);
    }
    RWTexture2D<uint> irr_atlas = getStorageImageUint(irr_id);
    RWTexture2D<float4> vis_atlas = getStorageImage(vis_id);
    const uint2 p = tile + 1u + gtid.xy;
    // the hysteresis is per cascade-0 update: sets updated less often blend more per update (the same time constant
    // in frames)
    const float h_eff = pow(gi.probe_hysteresis, max(float(traced_interval(gi, k)), 1.0f) * 0.5f);
    float alpha = max(1.0f - h_eff, 1.0f / float(history));
    // a moving object in view: follow it
    if (gs_moving != 0u) { alpha = max(alpha, 0.5f); }
    // a change in view (a quarter of the rays: fully) or around the probe: follow it as much
    float follow = saturate(4.0f * float(gs_changed) / float(max(rays, 1u)));
    if (gi.region_count > 0u) { follow = max(follow, region_weight(gi, origin, spacing)); }
    if (traced_is_volume(gi, k)) { follow = max(follow, gi_volume(gi, gi.volume_traced).follow); }
    alpha = max(alpha, lerp(alpha, 0.5f, follow));
    float3 new_irr;
    float2 new_vis;
    if (history == 1u)
    {
        new_irr = irr_w > 1e-4f ? irr / irr_w : valid_mean(rays);
        new_vis = vis_w > 1e-6f ? vis / vis_w : float2(max_d, max_d * max_d);
    }
    else
    {
        const float3 old_irr = unpack_rgb9e5(irr_atlas[p]);
        const float2 old_vis = vis_atlas[p].rg;
        new_irr = irr_w > 1e-4f ? lerp(old_irr, irr / irr_w, alpha) : old_irr;
        new_vis = vis_w > 1e-6f ? lerp(old_vis, vis / vis_w, alpha) : old_vis;
    }
    if (any(isnan(new_irr))) { new_irr = 0.0f; }
    const uint irr_packed = pack_rgb9e5_stochastic(new_irr, rng_seed(p, gi.frame + globals.noise_offset));
    irr_atlas[p] = irr_packed;
    vis_atlas[p] = float4(new_vis, 0.0f, 0.0f);
    gs_irr[index] = irr_packed;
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
        irr_atlas[tile + uint2(t)] = gs_irr[src];
        vis_atlas[tile + uint2(t)] = float4(gs_vis[src], 0.0f, 0.0f);
    }
}
