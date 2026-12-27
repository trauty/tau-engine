// the GI's probe passes (gi.h): the world data's rescale, the scrolled-in probes' reset, the probe rays with their
// cache requests (the screen's rays that want their cell too), the probes' update from them (the traced cascades and
// volume), the irradiance query
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_rgb9e5;
import tau_sampling;
import tau_sky;
import tau_tier;
import tau_trace;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(GiProbeSetParams, set_params);

float3 set_position(GiProbeSetParams p, uint slot)
{
    if (p.cascade != ~0u)
    { return (float3(probe_world_from_slot(p.origin, probe_slot_coords(slot))) + 0.5f) * p.spacing; }
    const float4 h = float4(float3(volume_slot_coords(p.dims, slot)) + 0.5f, 1.0f);
    return float3(dot(p.grid_to_world[0], h), dot(p.grid_to_world[1], h), dot(p.grid_to_world[2], h));
}

float3 set_ray_dir(GiProbeSetParams p, uint ray) { return probe_ray_dir(p.first_ray + ray); }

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

// this frame's part of the cache: entries untouched for EVICT frames freed, before the frame's inserts. An entry is
// empty (0) only where nothing lies past it, else swept: lookups go on over it
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi_cache_sweep(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint PART = TAU_GI_CACHE_ENTRIES / TAU_GI_CACHE_SWEEP;
    const uint now = cache_now(gi);
    const uint slot = (now % TAU_GI_CACHE_SWEEP) * PART + tid.x;
    const uint checksum = *cache_word(gi, slot, 0u);
    const bool live = checksum > CACHE_SWEPT && !cache_expired(*cache_word(gi, slot, 2u), now);
    if (!live && checksum != 0u)
    {
        const uint next = *cache_word(gi, (slot + 1u) & (TAU_GI_CACHE_ENTRIES - 1u), 0u);
        *((uint4*)gi.cache + slot) = uint4(next == 0u ? 0u : CACHE_SWEPT, 0u, 0u, 0u);
    }
    const uint count = WaveActiveCountBits(live);
    if (WaveIsFirstLane()) { InterlockedAdd(((uint*)gi.counters)[TAU_GI_COUNTER_LIVE], count); }
}

// a probe of the set is traced and updated: always, but one that saw only the sky at every IDLE-th update (a boost: at
// each), a buried one (inside geometry) not until its cascade scrolls; both at once in a change region (what buried it
// may have gone)
bool probe_due(GiData* gi, GiProbeSetParams p, uint slot, uint ps, float3 origin)
{
    if ((ps & (TAU_GI_PROBE_BURIED | TAU_GI_PROBE_SKY)) == 0u) { return true; }
    if (p.region_count > 0u && region_weight(gi, origin, p.spacing) > 0.0f) { return true; }
    if ((ps & TAU_GI_PROBE_BURIED) != 0u) { return false; }
    return p.hysteresis < TAU_GI_PROBE_HYSTERESIS ||
           (p.frame / max(p.update_interval, 1u) + slot) % TAU_GI_PROBE_IDLE == 0u;
}

// a thread per ray of the traced set (a cascade, or the traced volume): its hit record, and hits from
// outside into the cache (hit_from_outside)
[shader("compute")]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_probe_trace(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const GiProbeSetParams p = set_params;
    const uint k = p.set;
    const uint rays = p.rays;
    // compat: ray-major, a warp's rays parallel from neighbouring probes (the software walk's coherence)
    const uint probes = TAU_SOFTWARE_RAYS ? max(p.probes, 1u) : 1u;
    const uint slot = TAU_SOFTWARE_RAYS ? tid.x % probes : tid.x / rays;
    const uint ray = TAU_SOFTWARE_RAYS ? tid.x / probes : tid.x % rays;
    if (TAU_SOFTWARE_RAYS ? ray >= rays : slot >= p.probes) { return; }

    const float3 origin = set_position(p, slot);
    // the update writes the state: until then a new probe stays unread, its tile holds another one's light
    if (!probe_due(gi, p, slot, *((uint*)p.state + slot), origin)) { return; }
    const float3 dir = set_ray_dir(p, ray);

    TraceHit hit;
    const bool any_hit = trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    const uint probe = k * TAU_GI_PROBES_PER_CASCADE + slot;
    const bool outside = any_hit && hit_from_outside(hit);
    ((uint4*)p.hits)[probe * rays + ray] = pack_hit(hit, any_hit, outside);
    // the cache's answer doesn't depend on the requests' order (tau_radiance_cache.slang)
    if (outside)
    {
        const float3 n = hit_facing_normal(hit, dir);
        cache_insert_and_request(gi, origin + dir * hit.t, n, (probe << TAU_GI_JOB_RAY_BITS) | ray);
    }
}

// the screen's rays whose cell was missing or old last frame (gi_gather.slang cs_gi_gather_wanted), traced again: their
// hits into the cache as the probes'
[shader("compute")]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_wanted_trace(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint n = tid.x;
    if (n >= gi.wanted_count) { return; }
    uint4* wanted = (uint4*)gi.wanted + n;
    const uint4 ray = *wanted;
    const bool any_ray = ray.w != 0u;
    const uint count = WaveActiveCountBits(any_ray);
    if (WaveIsFirstLane()) { InterlockedAdd(((uint*)gi.counters)[TAU_GI_COUNTER_WANTED], count); }
    if (!any_ray) { return; }
    // once: a frame without a gather asks for nothing
    *wanted = 0u;
    const float3 origin = asfloat(ray.xyz);
    const float3 dir = wanted_dir(ray.w);
    TraceHit hit;
    if (!trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit) || !hit_from_outside(hit)) { return; }
    ((uint4*)gi.wanted_hits)[n] = pack_hit(hit, true, true);
    wanted_dirs(gi)[n] = ray.w;
    cache_insert_and_request(gi, origin + dir * hit.t, hit_facing_normal(hit, dir), TAU_GI_WANTED_JOBS + n);
}

static const uint TEXELS = TAU_GI_PROBE_OCT * TAU_GI_PROBE_OCT;
// a ray's light; w 0: a cache miss, left out of the irradiance
groupshared float4 gs_light[TAU_GI_PROBE_MAX_RAYS];
// its direction; w: the distance the visibility takes
groupshared float4 gs_ray[TAU_GI_PROBE_MAX_RAYS];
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
// rays into the sky
groupshared uint gs_sky;
// the stored irradiance's luminance x its texel's solid angle, the angle
groupshared float2 gs_old[TEXELS];
// how much of this update the mean takes (probe_blend)
groupshared float gs_alpha;

// over how many updates probe_blend judges a drift
static const float DRIFT_UPDATES = 16.0f;

// how much of this update the probe's mean takes: little while nothing changes, a long mean is a still one. More where
// something moves or changed, and where the light drifts off the mean without a word (a mover's shadow). The mean then
// starts over, its first updates forgotten first: they hold light still on its way. past: its state, 0 at its first
// update; light: this update's mean radiance, mean: the stored one; next: the state's COUNT_MAX to SPREAD
float probe_blend(GiData* gi, GiProbeSetParams p, uint slot, uint past, float3 origin, float light, float mean,
                  out uint next)
{
    const float rays = float(max(p.rays, 1u));
    // the hysteresis is per cascade-0 update: sets updated less often blend more per update (the same time constant
    // in frames)
    const float idle = (past & TAU_GI_PROBE_SKY) != 0u ? float(TAU_GI_PROBE_IDLE) : 1.0f;
    const float steps = max(float(p.update_interval), 1.0f) * 0.5f * idle;
    const float calm = 1.0f - pow(TAU_GI_PROBE_HYSTERESIS, steps);
    const float quick = 1.0f - pow(TAU_GI_PROBE_FOLLOW_HYSTERESIS, steps);
    float change = p.hysteresis < TAU_GI_PROBE_HYSTERESIS ? 1.0f - pow(p.hysteresis, steps) : 0.0f;
    // moving objects in view (an eighth of the rays: fully)
    if (gs_moving != 0u) { change = max(change, lerp(quick, 0.5f, saturate(8.0f * float(gs_moving) / rays))); }
    // a change in view (a quarter of the rays: fully) or around the probe
    float follow = saturate(4.0f * float(gs_changed) / rays);
    if (p.region_count > 0u) { follow = max(follow, region_weight(gi, origin, p.spacing)); }
    change = max(change, 0.5f * max(follow, p.follow));

    // the last updates' distance from the mean, as a share of how far off they were either way: near 1 the light
    // changed. Over a few updates only, a small bright spot that a ray finds now and then looks gone in between
    float drift = 0.0f;
    float spread = 1.0f;
    if (past != 0u)
    {
        drift = float(past >> TAU_GI_PROBE_DRIFT_SHIFT & 0xFFu) / 127.0f - 1.0f;
        spread = float(past >> TAU_GI_PROBE_SPREAD_SHIFT & 0xFFu) / 255.0f;
        const float off = clamp((light - mean) / max(light + mean, 1e-9f), -1.0f, 1.0f);
        spread += (abs(off) - spread) / DRIFT_UPDATES;
        drift += (off - drift) / DRIFT_UPDATES;
        change = max(change, quick * smoothstep(0.75f, 0.92f, abs(drift) / max(spread, 0.03f)));
    }
    // stored rounded at random: their small steps would be lost
    const uint3 rnd = pcg3d(uint3(p.set, slot, p.frame + globals.noise_offset));

    uint count = min((past & TAU_GI_PROBE_COUNT_MAX) + 1u, TAU_GI_PROBE_COUNT_MAX);
    bool followed = (past & TAU_GI_PROBE_FOLLOWED) != 0u;
    if (change > 0.0f && float(count) * change > 3.0f)
    {
        count = max(uint(3.0f / change), 1u);
        followed = true;
    }
    next = count | (followed ? TAU_GI_PROBE_FOLLOWED : 0u) |
           (uint((drift + 1.0f) * 127.0f + unorm32(rnd.x)) << TAU_GI_PROBE_DRIFT_SHIFT) |
           (min(uint(saturate(spread) * 255.0f + unorm32(rnd.y)), 255u) << TAU_GI_PROBE_SPREAD_SHIFT);
    return min(max(max(calm, change), (followed ? 3.0f : 1.0f) / float(count)), 1.0f);
}

// the probe's mean over its valid rays
float3 valid_mean(uint rays)
{
    float3 sum = 0.0f;
    float n = 0.0f;
    for (uint r = 0; r < rays; ++r)
    {
        sum += gs_light[r].rgb * gs_light[r].w;
        n += gs_light[r].w;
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

// a group per probe of the traced set (a cascade, or the traced volume), a thread per octahedral
// texel: the rays (the cache at hits from outside, the sky on a miss, black inside geometry) into cosine-weighted
// irradiance and the mean distance and its square, blended into the atlas; the border from groupshared. Buried per
// TAU_GI_PROBE_BURIED. The first update replaces the slot's last probe: a texel no valid ray reached takes the probe's
// mean, a probe without a valid ray stays unexposed (state 0) until its next trace
[shader("compute")]
[numthreads(TAU_GI_PROBE_OCT, TAU_GI_PROBE_OCT, 1)]
void cs_gi_probe_update<let FOG : bool, let FAR_SIDES : bool>(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID,
                                                              uint index: SV_GroupIndex)
{
    GiData* gi = gi_data();
    const GiProbeSetParams p = set_params;
    const uint k = p.set;
    const uint slot = gid.x;
    // one probe per group: uniform
    if (slot >= p.probes) { return; }
    uint* state = (uint*)p.state + slot;
    const uint ps = *state;
    const float3 origin = set_position(p, slot);
    if (!probe_due(gi, p, slot, ps, origin)) { return; }
    // updates since it was exposed, this one counted; a buried one's start over
    const uint past = (ps & TAU_GI_PROBE_BURIED) != 0u ? 0u : ps;
    const bool first = past == 0u;
    const uint updates = min(probe_updates(past) + 1u, 15u) << TAU_GI_PROBE_UPDATES_SHIFT;
    const uint rays = p.rays;
    const float spacing = p.spacing;
    const float max_d = spacing * TAU_GI_PROBE_VIS_MAX_SPACINGS;
    const float world_exposure = p.world_exposure;

    if (index == 0u)
    {
        gs_moving = 0u;
        gs_changed = 0u;
        gs_inside = 0u;
        gs_back = 0u;
        gs_missed = 0u;
        gs_sky = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (index < rays)
    {
        const float3 dir = set_ray_dir(p, index);
        const uint4 record = ((uint4*)p.hits)[(k * TAU_GI_PROBES_PER_CASCADE + slot) * rays + index];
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
            InterlockedAdd(gs_sky, 1u);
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
            const float3 n = hit_facing_normal(h, dir);
            const float3 hit_pos = origin + dir * h.t;
            valid = cache_lookup(gi, hit_pos, n, radiance) ? 1.0f : 0.0f;
            if (valid == 0.0f) { InterlockedAdd(gs_missed, 1u); }
            dist = h.t;
            const Instance inst = getBufferAs<Instance>(globals.instances)[h.instance];
            if ((inst.flags & TAU_INSTANCE_MOVING) != 0u) { InterlockedAdd(gs_moving, 1u); }
            if (p.region_count > 0u && region_weight(gi, hit_pos, 0.0f) > 0.0f) { InterlockedAdd(gs_changed, 1u); }
        }
        gs_light[index] = float4(radiance, valid);
        gs_ray[index] = float4(dir, min(dist, max_d));
        gs_hit_t[index] = hit ? h.t : TAU_FOG_FAR;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gs_inside * 4u > rays || gs_back * 4u > rays * 3u)
    {
        if (index == 0u) { *state = updates | TAU_GI_PROBE_BURIED; }
        return;
    }
    // a first update without a valid ray (every hit a cache miss): readers keep skipping it
    if (first && gs_missed == rays)
    {
        if (index == 0u) { *state = 0u; }
        return;
    }
    // the rays through the fog, off the froxels lit by this probe's mean incoming radiance (as if it were lit like the
    // probe): the irradiance holds the fogged light field
    if (FOG)
    {
        FogData* fog = fog_data();
        const float3 mean = valid_mean(rays);
        const uint region = FAR_SIDES ? anchor_region(gi, origin) : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (index < rays)
        {
            const uint3 q = pcg3d(uint3(k * TAU_GI_PROBES_PER_CASCADE + slot, index, p.frame + globals.noise_offset));
            gs_light[index].rgb =
                through_fog_prev<FAR_SIDES>(fog, origin, gs_ray[index].xyz, gs_hit_t[index], unorm32(q.z), region,
                                            gs_light[index].rgb, mean, world_exposure);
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
        const float4 ray = gs_ray[r];
        const float cosv = dot(n_t, ray.xyz);
        if (cosv <= 0.0f) { continue; }
        const float4 light = gs_light[r];
        const float w = cosv * light.w;
        irr += light.rgb * w;
        irr_w += w;
        const float wv = pow(cosv, 50.0f);
        vis += float2(ray.w, ray.w * ray.w) * wv;
        vis_w += wv;
    }

    const uint2 tile = p.cascade != ~0u ? probe_tile_origin(p.cascade, slot) : volume_tile_origin(slot);
    RWTexture2D<uint> irr_atlas = getStorageImageUint(p.irradiance);
    RWTexture2D<float4> vis_atlas = getStorageImage(p.visibility);
    const uint2 at_texel = tile + 1u + gtid.xy;
    const float3 old_irr = unpack_rgb9e5(irr_atlas[at_texel]);
    // x the texel's solid angle (octahedral)
    const float3 a_t = abs(n_t);
    const float area = (a_t.x + a_t.y + a_t.z) * (a_t.x + a_t.y + a_t.z) * (a_t.x + a_t.y + a_t.z);
    gs_old[index] = float2(luminance(old_irr) * area, area);
    GroupMemoryBarrierWithGroupSync();
    if (index == 0u)
    {
        float2 old = 0.0f;
        for (uint i = 0; i < TEXELS; ++i) { old += gs_old[i]; }
        uint next;
        gs_alpha = probe_blend(gi, p, slot, past, origin, luminance(valid_mean(rays)), old.x / old.y, next);
        // the fog's light changes along the longest rays too: none idles
        *state = next | updates | (!FOG && gs_sky == rays ? TAU_GI_PROBE_SKY : 0u);
    }
    GroupMemoryBarrierWithGroupSync();
    const float alpha = gs_alpha;
    float3 new_irr;
    float2 new_vis;
    if (first)
    {
        new_irr = irr_w > 1e-4f ? irr / irr_w : valid_mean(rays);
        new_vis = vis_w > 1e-6f ? vis / vis_w : float2(max_d, max_d * max_d);
    }
    else
    {
        const float2 old_vis = vis_atlas[at_texel].rg;
        new_irr = irr_w > 1e-4f ? lerp(old_irr, irr / irr_w, alpha) : old_irr;
        new_vis = vis_w > 1e-6f ? lerp(old_vis, vis / vis_w, alpha) : old_vis;
    }
    if (any(isnan(new_irr))) { new_irr = 0.0f; }
    const uint irr_packed = pack_rgb9e5_stochastic(new_irr, rng_seed(at_texel, p.frame + globals.noise_offset));
    // rounded stochastically as the irradiance: the hysteresis' small steps survive the half floats
    new_vis = round_half_stochastic(new_vis, noise_bytes(store_noise(uint3(at_texel, 0u), NOISE_ROUND_PROBES).x).xy);
    irr_atlas[at_texel] = irr_packed;
    vis_atlas[at_texel] = float4(new_vis, 0.0f, 0.0f);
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
