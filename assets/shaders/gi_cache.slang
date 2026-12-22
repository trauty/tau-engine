// the radiance cache's shading (gi.h): the jobs the probe rays queued, binned by the hit's material class and shaded
// once per class (each class's surface() through its own kernel); emission + the hit model (tau_hit_light.slang:
// Lambert, the directional light and the local lights at coarse visibility, the bounce: last frame's light,
// multi-bounce), a shaded class's shade() in its place. The bounce: gi.bounce_rays cosine rays per job before the
// shade (cs_gi_cache_bounce: the cache at a hit inside the probes' handoff, the far field past it), 0 the probes'
// irradiance at the cell. The debug views read the cache, the probes and their atlas
import tau_classes;
import tau_color;
import tau_decals;
import tau_fog;
import tau_gbuffer;
import tau_globals;
import tau_hit_light;
import tau_hit_material;
import tau_irradiance;
import tau_lighting;
import tau_math;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_rgb9e5;
import tau_sampling;
import tau_sky;
import tau_trace;
import tau_view;

#include "tau/rhi/shader_shared.h"

uint* counters(GiData* gi) { return (uint*)gi.counters; }

uint bin_word(uint bin) { return TAU_GI_BIN_FIRST + bin * TAU_GI_BIN_WORDS; }

// the budget's order, the same for every arrival order of the requests: a requested entry's class (never shaded, a
// hit in a change region, frames since shaded: 1-frame steps up to 8 past the reuse, then powers of two) above a
// per-frame hash of its key
uint request_bucket(GiData* gi, uint slot, uint claim)
{
    uint* entry = (uint*)gi.cache + slot * 4u;
    const uint now = cache_now(gi);
    const uint shaded = entry[3];
    uint cls = 15u;
    if (shaded != 0u)
    {
        if ((claim & TAU_GI_CLAIM_REGION) != 0u) { cls = 14u; }
        else
        {
            const uint late = max(now - shaded, TAU_GI_CACHE_REUSE + 1u) - TAU_GI_CACHE_REUSE;
            cls = late <= 8u ? late - 1u : min(5u + firstbithigh(late), 13u);
        }
    }
    return (cls << 12) | (pcg_hash(entry[0] ^ pcg_hash(now)) >> 20);
}

// run only over the budget (TAU_GI_COUNTER_OVER): each requested entry into its priority bucket
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_rank(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    if (tid.x >= c[TAU_GI_COUNTER_REQUESTS]) { return; }
    const uint slot = ((uint*)gi.requests)[tid.x];
    InterlockedAdd(c[TAU_GI_RANK_FIRST + request_bucket(gi, slot, ((uint*)gi.claims)[slot])], 1u);
}

groupshared uint gs_above[TAU_GI_SELECT_GROUP];
groupshared uint gs_threshold;

// run only over the budget: the lowest bucket whose requests and every higher bucket's fit it (all of them shaded)
[shader("compute")]
[numthreads(TAU_GI_SELECT_GROUP, 1, 1)]
void cs_gi_cache_select(uint index: SV_GroupIndex)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    // thread i the buckets of rank i from the top, PER of them
    const uint PER = TAU_GI_RANK_BUCKETS / TAU_GI_SELECT_GROUP;
    const uint top = TAU_GI_RANK_BUCKETS - index * PER;
    uint sum = 0u;
    for (uint i = 0u; i < PER; ++i) { sum += c[TAU_GI_RANK_FIRST + top - 1u - i]; }
    gs_above[index] = sum;
    if (index == 0u) { gs_threshold = TAU_GI_RANK_BUCKETS; }
    GroupMemoryBarrierWithGroupSync();
    // inclusive scan
    for (uint offset = 1u; offset < TAU_GI_SELECT_GROUP; offset <<= 1u)
    {
        const uint v = index >= offset ? gs_above[index - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gs_above[index] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint taken = index > 0u ? gs_above[index - 1u] : 0u;
    uint lowest = TAU_GI_RANK_BUCKETS;
    for (uint i = 0u; i < PER; ++i)
    {
        const uint b = top - 1u - i;
        taken += c[TAU_GI_RANK_FIRST + b];
        if (taken > gi.cache_budget) { break; }
        lowest = b;
    }
    InterlockedMin(gs_threshold, lowest);
    GroupMemoryBarrierWithGroupSync();
    if (index == 0u) { c[TAU_GI_COUNTER_THRESHOLD] = gs_threshold; }
}

// a requested entry at or above the threshold: shaded this frame, its job from the winning claim's hit (the bin by
// its class); every claim reset for the next frame
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_accept(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    if (tid.x >= c[TAU_GI_COUNTER_REQUESTS]) { return; }
    const uint slot = ((uint*)gi.requests)[tid.x];
    uint* claim = (uint*)gi.claims + slot;
    const uint won = *claim;
    *claim = 0u;
    const uint threshold = c[TAU_GI_COUNTER_THRESHOLD];
    if (threshold > 0u && request_bucket(gi, slot, won) < threshold) { return; }

    uint* entry = (uint*)gi.cache + slot * 4u;
    const uint shaded = entry[3];
    const uint now = cache_now(gi);
    uint n;
    InterlockedAdd(c[0], 1u, n);
    if (n >= gi.cache_budget) { return; }
    entry[3] = now;
    const uint job = (won & TAU_GI_CLAIM_JOB_MASK) - 1u;
    const uint age = shaded == 0u ? 0u : min(now - shaded, TAU_GI_JOB_AGE_MAX);
    ((uint2*)gi.jobs)[n] = uint2(slot, job | (age << TAU_GI_JOB_AGE_SHIFT) | (shaded == 0u ? TAU_GI_JOB_FIRST : 0u));
    const uint probe = job >> TAU_GI_JOB_RAY_BITS;
    const uint instance = hit_records(gi)[probe * gi.rays + (job & TAU_GI_JOB_RAY_MASK)].x & 0xFFFFFFu;
    const uint cls = hit_row(instance).material_class;
    const uint bin = cls < TAU_MATERIAL_CLASS_MAX && (gi.class_bins >> cls & 1u) != 0u ? cls : TAU_GI_PLAIN_BIN;
    uint k_bin;
    InterlockedAdd(c[bin_word(bin) + 3u], 1u, k_bin);
    ((uint*)gi.job_bin)[n] = (bin << 24) | k_bin;
}

// the job count -> the bin scatter's dispatch; each bin's place in the job order and its shade's dispatch
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_gi_cache_args(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    const uint count = min(c[0], gi.cache_budget);
    c[1] = (count + TAU_GI_CACHE_GROUP - 1u) / TAU_GI_CACHE_GROUP;
    c[2] = 1u;
    c[3] = 1u;
    uint base = 0u;
    for (uint bin = 0; bin < TAU_GI_BINS; ++bin)
    {
        const uint b = bin_word(bin);
        const uint n = c[b + 3u];
        c[b] = (n + TAU_GI_CACHE_GROUP - 1u) / TAU_GI_CACHE_GROUP;
        c[b + 1u] = 1u;
        c[b + 2u] = 1u;
        c[b + 4u] = base;
        base += n;
    }
}

// job n -> its place in its bin
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_bin(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    if (tid.x >= min(c[0], gi.cache_budget)) { return; }
    const uint b = ((uint*)gi.job_bin)[tid.x];
    ((uint*)gi.job_order)[c[bin_word(b >> 24) + 4u] + (b & 0xFFFFFFu)] = tid.x;
}

struct CacheJob
{
    // in the job order (its traced bounce)
    uint index;
    uint slot;
    bool first;
    uint age;
    TraceHit hit;
    float3 dir;
    // the hit's texture level: a rough ray cone, the cell is coarse anyway
    float lod;
};

// this thread's job of `bin`; false: none, or its ray missed
bool load_job(GiData* gi, uint bin, uint index, out CacheJob job)
{
    job = {};
    uint* c = counters(gi);
    const uint b = bin_word(bin);
    if (index >= c[b + 3u]) { return false; }
    job.index = ((uint*)gi.job_order)[c[b + 4u] + index];
    const uint2 j = ((uint2*)gi.jobs)[job.index];
    job.slot = j.x;
    job.first = (j.y & TAU_GI_JOB_FIRST) != 0u;
    job.age = (j.y >> TAU_GI_JOB_AGE_SHIFT) & TAU_GI_JOB_AGE_MAX;
    const uint probe = (j.y & TAU_GI_JOB_PROBE_MASK) >> TAU_GI_JOB_RAY_BITS;
    const uint ray = j.y & TAU_GI_JOB_RAY_MASK;
    if (!unpack_hit(hit_records(gi)[probe * gi.rays + ray], job.hit)) { return false; }
    job.dir = traced_ray_dir(gi, traced_set_of(probe), ray);
    job.lod = clamp(log2(max(job.hit.t, 1e-3f) * 0.01f * 1024.0f), 0.0f, 10.0f);
    return true;
}

// light-backed decal emission reaches the GI through its area light
void job_decals(GiData* gi, CacheJob job, SurfaceInput s, inout MaterialSample m)
{
    if (gi.decals.count == 0u) { return; }
    const Instance inst = getBufferAs<Instance>(globals.instances)[job.hit.instance];
    const uint ctx = gi.decal_gi != 0u ? TAU_DECAL_CONTEXT_GI : 0u;
    apply_decals(gi.decals, globals.camera_pos.xyz, s, float3(0.0f), float3(0.0f), decal_receive(inst) | ctx,
                 FixedLod(job.lod), m);
}

// radiance x the world exposure into the job's entry
void store_job(GiData* gi, CacheJob job, SurfaceInput s, float3 radiance)
{
    const Instance inst = getBufferAs<Instance>(globals.instances)[job.hit.instance];
    if (any(isnan(radiance)) || any(isinf(radiance))) { radiance = 0.0f; }

    uint* entry = (uint*)gi.cache + job.slot * 4u;
    const float3 prev = unpack_rgb9e5(entry[1]);
    // the blend is per REUSE frames: an entry only the outer cascades touch is shaded less often and blends more per
    // shade (the same time constant in frames)
    float blend = 1.0f - pow(1.0f - gi.cache_blend, max(float(job.age) / float(TAU_GI_CACHE_REUSE), 1.0f));
    // on a moving instance the cell is another surface point every frame: no history
    if ((inst.flags & TAU_INSTANCE_MOVING) != 0u) { blend = 1.0f; }
    // something changed here lately
    if (gi.region_count > 0u) { blend = max(blend, region_weight(gi, s.position, 0.0f)); }
    // seeded by the key, not the slot (where a key lands depends on the order of inserts)
    entry[1] = pack_rgb9e5_stochastic(job.first ? radiance : lerp(prev, radiance, blend),
                                      pcg_hash(entry[0] + pcg_hash(gi.frame + globals.noise_offset)));
}

// the job's traced bounce (cs_gi_cache_bounce), 0 without one
float3 job_traced_bounce(GiData* gi, CacheJob job)
{ return gi.bounce_rays > 0u ? unpack_rgb9e5(((uint*)gi.bounce)[job.index]) : 0.0f; }

void shade_job(GiData* gi, CacheJob job, SurfaceInput s, MaterialSample m)
{
    job_decals(gi, job, s, m);
    const float3 albedo = m.albedo * (1.0f - m.metallic);
    store_job(gi, job, s,
              cache_hit_model(gi, m.emission, s.position, s.geo_normal, s.normal, job.dir, albedo, job_traced_bounce(gi, job)));
}

// a class's jobs (bin pc.custom_data) through its surface()
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_shade<C : IMaterialClass>(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    CacheJob job;
    if (!load_job(gi, pc.custom_data, tid.x, job)) { return; }
    const SurfaceInput s = hit_surface(job.hit, job.dir, false);
    const MaterialSample m = load_material<C>(hit_row(job.hit.instance).data).surface(s, FixedLod(job.lod));
    shade_job(gi, job, s, m);
}

// a shaded class's jobs through its shade(), seen head-on (view = the shading normal): a cell's value serves rays
// from every direction
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_shade_shaded<C : IShadedClass>(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    CacheJob job;
    if (!load_job(gi, pc.custom_data, tid.x, job)) { return; }
    SurfaceInput s = hit_surface(job.hit, job.dir, false);
    const FixedLod lod = FixedLod(job.lod);
    const C material = load_material<C>(hit_row(job.hit.instance).data);
    MaterialSample m = material.surface(s, lod);
    job_decals(gi, job, s, m);
    s.view = m.normal;
    const float exposure = gi_world_exposure(gi);
    HitLight<VIS_COARSE> light = hit_light<VIS_COARSE>(s, job.dir, gi.lights, gi.shadowed_lights, exposure);
    light.bounce = job_traced_bounce(gi, job);
    store_job(gi, job, s, (m.emission + material.shade(s, m, lod, light)) * exposure);
}

// the plain bin: classless rows, classes without a kernel
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_shade_plain(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    CacheJob job;
    if (!load_job(gi, TAU_GI_PLAIN_BIN, tid.x, job)) { return; }
    const SurfaceInput s = hit_surface(job.hit, job.dir, false);
    const MaterialSample m = hit_material(job.hit.instance, s, FixedLod(job.lod));
    shade_job(gi, job, s, m);
}

// one ray of a job's bounce from origin: the cache at a hit inside the handoff (a miss: the gather's fallback, the
// albedo x the probes in front of the hit), past it the far field at the handoff, no hit that far field blended into
// the sky (as the gather); x the world exposure. t: how far the fog along it reaches
float3 bounce_ray(GiData* gi, float3 origin, float3 dir, float handoff, out float t)
{
    const float world_exposure = gi_world_exposure(gi);
    TraceHit hit;
    const bool found = trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_GI, hit);
    t = found ? min(hit.t, handoff) : TAU_FOG_FAR;
    // the probes, read once: the far field at the handoff, at a cache miss the light on the hit's surface
    float3 at = origin + dir * handoff;
    float3 towards = dir;
    float3 emission = 0.0f;
    float3 albedo = 1.0f;
    if (found && hit.t <= handoff)
    {
        // inside geometry
        if (!hit_from_outside(hit)) { return 0.0f; }
        float3 hit_ng = hit_geo_normal(hit);
        if (dot(hit_ng, dir) > 0.0f) { hit_ng = -hit_ng; }
        float3 cached;
        uint slot;
        if (cache_lookup(gi, origin + dir * hit.t, hit_ng, cached, slot)) { return cached; }
        const SurfaceInput s = hit_surface(hit, dir, false);
        const MaterialSample m = hit_material(hit.instance, s, FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
        emission = m.emission * world_exposure;
        albedo = m.albedo * (1.0f - m.metallic);
        at = origin + dir * (hit.t - hit_backoff(handoff, hit.t));
        towards = hit_ng;
    }
    const float3 far = emission + albedo * sample_irradiance_far(gi, at, towards, false);
    if (found) { return far; }
    const float ratio = luminance(far) / max(luminance(sky_irradiance_over_pi(dir) * world_exposure), 1e-4f);
    return lerp(far, sky_radiance(dir, TAU_GI_GATHER_SKY_ANGLE) * world_exposure,
                smoothstep(TAU_GI_GATHER_SKY_LO, TAU_GI_GATHER_SKY_HI, ratio));
}

// a thread per job: its bounce, E / pi x the world exposure, from gi.bounce_rays cosine rays around the hit's vertex
// normal (bounce_ray, the handoff by the cell's cascade); last frame's cache and probes (the shade writes after). Each
// ray through the fog as the probes' rays (gi_probes.slang), its own light standing in for the probe's mean. Noise from
// the entry's key and the frame: the same whatever the job order. Switch FAR_SIDES: a far side's cells read its
// region's virtual grid (GiData.anchor_regions)
[shader("compute")]
[numthreads(TAU_GI_CACHE_GROUP, 1, 1)]
void cs_gi_cache_bounce<let FAR_SIDES : bool>(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    uint* c = counters(gi);
    if (tid.x >= min(c[0], gi.cache_budget)) { return; }
    const uint2 j = ((uint2*)gi.jobs)[tid.x];
    const uint probe = (j.y & TAU_GI_JOB_PROBE_MASK) >> TAU_GI_JOB_RAY_BITS;
    const uint ray = j.y & TAU_GI_JOB_RAY_MASK;
    TraceHit hit;
    float3 e = 0.0f;
    if (unpack_hit(hit_records(gi)[probe * gi.rays + ray], hit))
    {
        const SurfaceInput s = hit_surface(hit, traced_ray_dir(gi, traced_set_of(probe), ray), false);
        const float3 origin = offset_ray_origin(s.position, s.geo_normal);
        const float handoff = probe_handoff(gi, s.position);
        const float world_exposure = gi_world_exposure(gi);
        const uint key = ((uint*)gi.cache)[j.x * 4u];
        const uint rays = min(gi.bounce_rays, TAU_GI_BOUNCE_MAX_RAYS);
        FogData* fog = fog_data();
        const bool fog_rays = fog != nullptr && (fog.flags & TAU_FOG_RAYS) != 0u;
        const uint region = FAR_SIDES && fog_rays ? anchor_region(gi, s.position) : 0u;
        for (uint r = 0; r < rays; ++r)
        {
            const uint3 q = pcg3d(uint3(key, r, gi.frame + globals.noise_offset));
            float3 dir = sample_cosine(s.normal, float2(unorm32(q.x), unorm32(q.y)));
            // above the geometric surface
            if (dot(dir, s.geo_normal) <= 0.0f) { dir = reflect(dir, s.geo_normal); }
            float t;
            float3 radiance = bounce_ray(gi, origin, dir, handoff, t);
            if (fog_rays)
            {
                const FogMedium m = fog_medium(fog, origin);
                const float T = exp(-fog_optical_depth(fog, origin, dir, t));
                float3 J;
                if (FAR_SIDES ? world_source_prev(fog, origin + dir * min(0.5f * t, TAU_FOG_SOURCE_MAX), region, J)
                              : (fog.flags & TAU_FOG_SOURCE_PREV) != 0u &&
                                    froxel_source(fog, origin + dir * min(0.5f * t, TAU_FOG_SOURCE_MAX), J))
                {
                    J *= world_exposure / max(globals.prev_exposure, 1e-30f);
                }
                else
                {
                    J = m.sigma_t > 1e-6f ? (m.sigma_s / m.sigma_t) * radiance + m.emission * world_exposure / m.sigma_t
                                          : 0.0f;
                }
                radiance = radiance * T + J * (1.0f - T);
            }
            const float lum = luminance(radiance);
            if (!all(isfinite(radiance)) || !(lum >= 0.0f)) { radiance = 0.0f; }
            else if (lum > TAU_GI_GATHER_FIREFLY) { radiance *= TAU_GI_GATHER_FIREFLY / lum; }
            e += radiance;
        }
        e /= float(max(rays, 1u));
    }
    ((uint*)gi.bounce)[tid.x] = pack_rgb9e5(e);
}

// the atlas fit to the screen width: irradiance pre exposed, or the mean distance over the visibility's range (raw)
float4 atlas_view(GiData* gi, uint2 px, uint view)
{
    const float2 texel = float2(px) * (float(TAU_GI_ATLAS_WIDTH) / float(globals.render_size.x));
    if (texel.y >= float(TAU_GI_ATLAS_HEIGHT)) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float2 uv = (texel + 0.5f) / float2(TAU_GI_ATLAS_WIDTH, TAU_GI_ATLAS_HEIGHT);
    const SamplerState linear = getSampler(SAMPLER_LINEAR_CLAMP);
    if (view == TAU_DEBUG_VIEW_GI_PROBE_IRRADIANCE)
    {
        const float3 e = getTexture(gi.irr_sampled).SampleLevel(linear, uv, 0.0f).rgb;
        return float4(e / gi_world_exposure(gi) * globals.exposure, 1.0f);
    }
    const uint cascade = uint(texel.y) / (TAU_GI_ATLAS_ROWS_PER_CASCADE * TAU_GI_PROBE_TILE);
    const float max_d = gi.cascades[cascade].spacing * TAU_GI_PROBE_VIS_MAX_SPACINGS;
    const float d = getTexture(gi.vis_sampled).SampleLevel(linear, uv, 0.0f).r / max_d;
    return float4(srgb_to_linear(float3(saturate(d))), 1.0f);
}

// the cache at the G-buffer: a colour per cell (raw), or its radiance pre-exposed (alpha 0 where it holds none, a dark
// magenta checker); the probes' irradiance at the G-buffer (pre-exposed), tinted green by the winning local volume's
// weight; the atlas
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gi_cache_view(uint3 tid: SV_DispatchThreadID)
{
    const GiViewParams p = getBufferAs<GiViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    GiData* gi = gi_data();
    if (globals.gi == 0u)
    {
        color[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    if (p.view == TAU_DEBUG_VIEW_GI_PROBE_IRRADIANCE || p.view == TAU_DEBUG_VIEW_GI_PROBE_VISIBILITY)
    {
        color[tid.xy] = atlas_view(gi, tid.xy, p.view);
        return;
    }
    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (d <= 0.0f)
    {
        color[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
    const float4 w = unproject_rel(uv, d);
    const float3 pos = globals.camera_pos.xyz + w.xyz / w.w;
    const float4 nrm = getStorageImage(p.normal)[tid.xy];
    if (p.view == TAU_DEBUG_VIEW_GI_IRRADIANCE || p.view == TAU_DEBUG_VIEW_GI_VOLUMES)
    {
        float3 e = sample_irradiance(gi, pos, oct_decode(nrm.xy), normalize(-w.xyz / w.w)) / gi_world_exposure(gi) *
                   globals.exposure;
        if (p.view == TAU_DEBUG_VIEW_GI_VOLUMES)
        {
            float t;
            winning_volume(gi, pos, t);
            // the tint as bright as the irradiance, a floor where it is black
            const float luma = max(luminance(e), 0.05f);
            e = lerp(e, float3(0.1f, 0.9f, 0.2f) * (luma / 0.7f), 0.45f * t);
        }
        color[tid.xy] = float4(e, 1.0f);
        return;
    }
    const float3 ng = oct_decode(nrm.zw);
    if (p.view == TAU_DEBUG_VIEW_GI_CACHE_CELLS)
    {
        const uint h = cache_key(gi, pos, ng).checksum;
        const float3 c = float3(float(h & 0xFFu), float((h >> 8) & 0xFFu), float((h >> 16) & 0xFFu)) / 255.0f;
        color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
        return;
    }
    float3 radiance;
    uint slot;
    if (cache_lookup(gi, pos, ng, radiance, slot))
    {
        color[tid.xy] = float4(radiance / gi_world_exposure(gi) * globals.exposure, 1.0f);
        return;
    }
    const bool odd = (((tid.x >> 3) ^ (tid.y >> 3)) & 1u) != 0u;
    color[tid.xy] = float4(odd ? float3(0.05f, 0.0f, 0.05f) : float3(0.013f, 0.0f, 0.013f), 0.0f);
}
