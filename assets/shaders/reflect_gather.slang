// the light around the reflections' hits (reflect_trace.slang), by a short ray from each: ReflectParams.gather
import tau_gbuffer;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_lists;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_reflect_rays;
import tau_rgb9e5;
import tau_sampling;
import tau_trace;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(ReflectParams, params);

// a small bright lamp is found by few of the gather's rays, and each find would stand out. So the rays note where they
// found far more light than around (GUIDE_MIN x) and a share of next frame's aim there, each weighed by how likely its
// direction was: the mean stays the same whatever the notes say, they hold no light
static const float GUIDE_MIN = 5.0f;
static const float GUIDE_SHARE = 0.3f;
// aimed at within this share of the ray's reach
static const float GUIDE_RADIUS = 0.25f;

// ReflectParams.guides_out: atomics need the format told
[[vk::binding(2, 0)]]
[[vk::image_format("r32ui")]]
RWTexture2D<uint> guide_images[];

// where the notes of a surface around pos are. A note: its priority, 11 bits | the point in the box of 5 cells around,
// 7 bits an axis
struct GuidePlace
{
    float3 center;
    float cell;
    uint2 texel; // the first of TAU_REFL_GUIDES

    uint pack(float3 at, uint priority)
    {
        const uint3 q = uint3(clamp((at - center) / (5.0f * cell) + 0.5f, 0.0f, 0.999f) * 128.0f);
        return (priority << 21u) | (q.x << 14u) | (q.y << 7u) | q.z;
    }

    float3 point(uint note)
    {
        const float3 q = float3(uint3(note >> 14u, note >> 7u, note) & 127u);
        return center + ((q + 0.5f) / 128.0f - 0.5f) * (5.0f * cell);
    }
};

GuidePlace guide_place(float3 pos, float3 ng, float reach)
{
    GuidePlace g;
    g.cell = exp2(floor(log2(reach)));
    const int3 c = int3(floor(pos / g.cell));
    g.center = (float3(c) + 0.5f) * g.cell;
    const float3 a = abs(ng);
    const uint axis = a.x > a.y ? (a.x > a.z ? 0u : 2u) : (a.y > a.z ? 1u : 2u);
    const uint side = axis * 2u + (ng[axis] < 0.0f ? 1u : 0u);
    // two places on the same texels: rays aimed at nothing, no wrong light
    const uint h =
        pcg_hash(uint(c.x) + pcg_hash(uint(c.y) + pcg_hash(uint(c.z) + pcg_hash(side + 6u * asuint(g.cell)))));
    g.texel = uint2(h % (TAU_REFL_GUIDES_WIDTH / TAU_REFL_GUIDES) * TAU_REFL_GUIDES,
                    (h >> 16u) % TAU_REFL_GUIDES_HEIGHT);
    return g;
}

// note i's cone from origin: axis | the cosine at its edge; false: no note, or behind the surface
bool guide_cone(uint guides, GuidePlace g, uint i, float3 origin, float3 ng, float radius, out float4 cone)
{
    cone = 0.0f;
    const uint note = getStorageImageUint(guides)[g.texel + uint2(i, 0u)];
    if (note == 0u) { return false; }
    const float3 d = g.point(note) - origin;
    const float d2 = max(dot(d, d), 1e-8f);
    cone = float4(d / sqrt(d2), sqrt(1.0f - min(radius * radius / d2, 0.75f)));
    return dot(cone.xyz, ng) > 0.0f;
}

// a cosine ray, GUIDE_SHARE of them into the notes' cones instead; weight: the cosine's density / the mixture's
float3 guided_dir(uint guides, float3 pos, float3 origin, float3 ng, float reach, float2 rnd, out float weight)
{
    weight = 1.0f;
    float2 u = rnd;
    const GuidePlace g = guide_place(pos, ng, reach);
    const float radius = GUIDE_RADIUS * reach;
    const bool aims = u.x < GUIDE_SHARE;
    u.x = aims ? u.x / GUIDE_SHARE : (u.x - GUIDE_SHARE) / (1.0f - GUIDE_SHARE);
    // one of the notes, each as likely; u.x stays uniform
    float4 cone = 0.0f;
    float4 other;
    uint n = 0u;
    for (uint i = 0u; i < TAU_REFL_GUIDES; ++i)
    {
        if (!guide_cone(guides, g, i, origin, ng, radius, other)) { continue; }
        ++n;
        const float s = u.x * float(n);
        if (!aims) { continue; }
        if (s < 1.0f)
        {
            cone = other;
            u.x = s;
        }
        else { u.x = (s - 1.0f) / float(n - 1u); }
    }
    if (n == 0u) { return sample_cosine(ng, rnd); }
    const float3 dir = aims ? sample_cone(cone.xyz, cone.w, u) : sample_cosine(ng, u);
    const float lobe = max(dot(dir, ng), 0.0f) / PI;
    float cones = 0.0f;
    for (uint i = 0u; i < TAU_REFL_GUIDES; ++i)
    {
        if (guide_cone(guides, g, i, origin, ng, radius, other) && dot(dir, other.xyz) >= other.w - 1e-6f)
        {
            cones += 1.0f / (2.0f * PI * max(1.0f - other.w, 1e-6f));
        }
    }
    weight = lobe / max((1.0f - GUIDE_SHARE) * lobe + GUIDE_SHARE / float(n) * cones, 1e-9f);
    return dir;
}

struct Gathered
{
    float3 irradiance; // E / pi x the GI's world exposure
    float bright;      // the luminance of what the ray hit, 0: nothing to note
    float3 at;         // where
};

// the irradiance at a point by a cosine ray as far as the probes resolve nothing (reach: probe_handoff), the light
// where it ends. Read at the point, the probes' spacing would show as patches in a sharp mirror, and the light right
// beside a lamp would be missing in a rough one
Gathered gather_irradiance(GiData* gi, uint guides, float3 pos, float3 ng, float reach, float2 u, float pick)
{
    Gathered r;
    r.irradiance = 0.0f;
    r.bright = 0.0f;
    r.at = 0.0f;
    // the probes at the point
    float3 at = pos + ng * (0.5f * reach / TAU_GI_HANDOFF_SPACINGS);
    float3 towards = ng;
    float weight = 1.0f;
    const float3 origin = offset_ray_origin(pos, ng);
    const float3 dir = guides != TAU_BINDLESS_NONE ? guided_dir(guides, pos, origin, ng, reach, u, weight)
                                                   : sample_cosine(ng, u);
    // aimed below the surface
    if (weight <= 0.0f) { return r; }
    TraceHit hit;
    if (!trace_closest(origin, dir, reach, TAU_RAY_MASK_GI, hit))
    {
        at = origin + dir * reach;
        towards = dir;
    }
    else
    {
        // inside geometry
        if (!hit_from_outside(hit)) { return r; }
        const float3 hit_ng = hit_facing_normal(hit, dir);
        float3 cached;
        r.at = origin + dir * hit.t;
        if (cache_lookup(gi, r.at, hit_ng, cached))
        {
            r.irradiance = cached * weight;
            r.bright = luminance(cached);
            return r;
        }
        // no cell there: the probes at the point
    }
    r.irradiance = sample_irradiance_seen(gi, at, towards, pick) * weight;
    return r;
}

// notes a find for next frame's rays: the brightest win, mixed with chance (the same whatever the threads' order)
void note_guide(uint guides, uint2 q, float3 pos, float3 ng, float reach, float3 at, float above)
{
    const GuidePlace g = guide_place(pos, ng, reach);
    // neighbouring finds side by side
    const uint3 c = uint3(int3(floor(at / (0.25f * g.cell))));
    const uint i = pcg_hash(c.x + pcg_hash(c.y + pcg_hash(c.z))) % TAU_REFL_GUIDES;
    const float r = noise_bytes(store_noise(uint3(q, 1u), NOISE_HIT_GATHER).y).x;
    const uint priority = uint(clamp((log2(above) - log2(-log2(r))) * 100.0f + 300.0f, 1.0f, 2047.0f));
    InterlockedMax(guide_images[NonUniformResourceIndex(guides)][g.texel + uint2(i, 0u)], g.pack(at, priority));
}

static const uint GATHER_THREADS = TAU_REFL_GROUP * TAU_REFL_GROUP;
// the group's irradiances (w 0: none), where, and the normal
groupshared float4 gs_gathered[GATHER_THREADS];
groupshared float3 gs_gathered_at[GATHER_THREADS];
groupshared float3 gs_gathered_ng[GATHER_THREADS];
groupshared uint gs_gathers;

// its rows' sums of the luminance | how many
groupshared float2 gs_rows[TAU_REFL_GROUP];

// the irradiance the trace left out (RayResult.later): one ray's, shared with the group's rays around it that hit the
// same plane nearby (a mirror's image is sharp, the light on what it shows is not), into the ray's radiance. Few rays
// find a small lamp: what lies above the group's mean is shared by the whole group, the rest closer by. The groups lie
// elsewhere every frame, else their edges would show
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_gather(uint3 gid: SV_GroupID, uint3 local: SV_GroupThreadID, uint index: SV_GroupIndex)
{
    static const float SIGMA = 2.0f;
    const ReflectParams p = params;
    uint2 group;
    if (!list_entry(p, LIST_GATHER, list_group(gid.xy), group)) { return; }
    if (index == 0u) { gs_gathers = 0u; }
    GroupMemoryBarrierWithGroupSync();
    const uint2 q = group * TAU_REFL_GROUP + local.xy - gather_shift();
    float3 later = 0.0f;
    // unsigned: also none before the first texel
    if (all(q < ray_grid(p)) && getStorageImage(p.ray_b)[q].w > NO_RAY)
    {
        later = unpack_rgb9e5(getStorageImageUint(p.gather)[q]);
    }
    const bool gathers = any(later > 0.0f);
    float3 pos = 0.0f;
    float3 ng = 0.0f;
    float4 found = 0.0f;
    float share_k = 0.0f;
    float reach = 0.0f;
    float bright = 0.0f;
    float3 bright_at = 0.0f;
    if (gathers)
    {
        InterlockedOr(gs_gathers, 1u);
        const uint4 at = getStorageImageUint4(p.gather_at)[q];
        pos = asfloat(at.xyz);
        ng = oct_decode(unpackSnorm2x16ToFloat(at.w));
        GiData* gi = gi_data();
        const float4 picks = noise_bytes(store_noise(uint3(q, 0u), NOISE_HIT_GATHER).x);
        reach = probe_handoff(gi, pos);
        // the finds are shared within a tenth of the rays' reach
        const float near = 0.1f * reach;
        const Gathered r = gather_irradiance(gi, p.guides_in, pos, ng, reach,
                                             screen_noise_strided(q, NOISE_HIT_GATHER), picks.z);
        const float raw = 1.0f / gi_world_exposure(gi);
        found.rgb = r.irradiance * raw;
        bright = r.bright * raw;
        bright_at = r.at;
        share_k = 1.0f / (2.0f * near * near);
        found.w = all(isfinite(found.rgb)) ? 1.0f : 0.0f;
    }
    gs_gathered[index] = found.w > 0.0f ? found : 0.0f;
    gs_gathered_at[index] = pos;
    gs_gathered_ng[index] = ng;
    GroupMemoryBarrierWithGroupSync();
    if (gs_gathers == 0u) { return; }
    if (index < TAU_REFL_GROUP)
    {
        float2 row = 0.0f;
        for (uint i = 0u; i < TAU_REFL_GROUP; ++i)
        {
            const float4 e = gs_gathered[index * TAU_REFL_GROUP + i];
            row += float2(luminance(e.rgb), e.w);
        }
        gs_rows[index] = row;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!gathers) { return; }
    float2 all_rows = 0.0f;
    for (uint i = 0u; i < TAU_REFL_GROUP; ++i) { all_rows += gs_rows[i]; }
    const float mean = all_rows.x / max(all_rows.y, 1.0f);

    const int2 c = int2(index % TAU_REFL_GROUP, index / TAU_REFL_GROUP);
    // how far off the plane still counts (m)
    const float plane_k = 1.0f / (0.05f + 0.01f * getStorageImage(p.ray_b)[q].w);
    float3 high = 0.0f;
    float3 low = 0.0f;
    float high_w = 0.0f;
    float low_w = 0.0f;
    for (uint i = 0u; i < GATHER_THREADS; ++i)
    {
        const float4 e = gs_gathered[i];
        if (e.w <= 0.0f) { continue; }
        const float3 off = gs_gathered_at[i] - pos;
        const float2 d = float2(int2(i % TAU_REFL_GROUP, i / TAU_REFL_GROUP) - c);
        const float w = exp(-dot(off, off) * share_k) * saturate(1.0f - abs(dot(off, ng)) * plane_k) *
                        saturate(4.0f * dot(gs_gathered_ng[i], ng) - 3.0f);
        const float k = w * exp(-dot(d, d) / (2.0f * SIGMA * SIGMA));
        const float3 below = e.rgb * min(1.0f, mean / max(luminance(e.rgb), 1e-9f));
        high += (e.rgb - below) * w;
        low += below * k;
        high_w += w;
        low_w += k;
    }
    if (low_w <= 0.0f) { return; }
    const float3 e = high / high_w + low / low_w;
    getStorageImage(p.ray_a)[q] += float4(later * e, 0.0f);
    const float times = bright / max(luminance(e), 1e-9f);
    if (times > GUIDE_MIN) { note_guide(p.guides_out, q, pos, ng, reach, bright_at, times); }
}
