// the probes' atlas (shader_shared.h TAU_GI_ATLAS_*) and the irradiance lookup over the cascades: E / pi x the world
// exposure (diffuse = albedo x value)
module tau_irradiance;

import tau_gbuffer;
import tau_globals;
import tau_probes;
import tau_sky;

#include "tau/rhi/shader_shared.h"

public float gi_world_exposure(GiData* gi) { return gi.world_exposure; }

// a probe's tile, its top-left texel
public uint2 probe_tile_origin(uint cascade, uint slot)
{
    return uint2(slot % TAU_GI_ATLAS_PROBES_X, cascade * TAU_GI_ATLAS_ROWS_PER_CASCADE + slot / TAU_GI_ATLAS_PROBES_X) *
           TAU_GI_PROBE_TILE;
}

// dir inside a probe's tile interior (the border makes bilinear seamless)
public float2 probe_atlas_uv(uint cascade, uint slot, float3 dir)
{
    const float2 texel =
        float2(probe_tile_origin(cascade, slot)) + 1.0f + (oct_encode(dir) * 0.5f + 0.5f) * float(TAU_GI_PROBE_OCT);
    return texel / float2(TAU_GI_ATLAS_WIDTH, TAU_GI_ATLAS_HEIGHT);
}

// texel t (0..OCT-1) of a tile interior
public float3 probe_texel_dir(uint2 t)
{ return oct_decode((float2(t) + 0.5f) / float(TAU_GI_PROBE_OCT) * 2.0f - 1.0f); }

float4 atlas(uint id, float2 uv) { return getTexture(id).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f); }

float sq(float x) { return x * x; }

// one probe's weight (smooth back face, Chebyshev visibility, small weights crushed) x trilinear; n 0 in free space;
// reads dir, and dir2 with the same weight when TWO
void accumulate_probe<let TWO : int>(GiData* gi, uint cascade, uint slot, float3 ppos, float3 pos, float3 biased,
                                     float3 n, float3 dir, float3 dir2, float tri, inout float3 sum, inout float3 sum2,
                                     inout float wsum)
{
    const float3 to_probe = normalize(ppos - pos);
    float w = sq((dot(to_probe, n) + 1.0f) * 0.5f) + 0.2f;

    const float3 d = biased - ppos;
    const float dist = length(d);
    const float2 m = atlas(gi.vis_sampled, probe_atlas_uv(cascade, slot, d / max(dist, 1e-4f))).rg;
    if (dist > m.x)
    {
        const float var = abs(m.x * m.x - m.y);
        const float cheb = var / (var + sq(dist - m.x));
        w *= max(cheb * cheb * cheb, 0.05f);
    }
    w = max(w, 1e-6f);
    if (w < 0.2f) { w *= w * w / (0.2f * 0.2f); }
    w *= tri;

    sum += atlas(gi.irr_sampled, probe_atlas_uv(cascade, slot, dir)).rgb * w;
    if (TWO != 0) { sum2 += atlas(gi.irr_sampled, probe_atlas_uv(cascade, slot, dir2)).rgb * w; }
    wsum += w;
}

// trilinear over the 8 probes around the offset point; never-traced (counted in fresh) and buried ones skipped
float3 sample_cascade<let TWO : int>(GiData* gi, uint cascade, float3 pos, float3 n, float3 dir, float3 dir2, float3 v,
                                     float bias_max, out float wsum, out float3 r2, out uint fresh)
{
    const GiCascade c = gi.cascades[cascade];
    const float3 bias = (n * TAU_GI_PROBE_NORMAL_BIAS + v * TAU_GI_PROBE_VIEW_BIAS) * c.spacing;
    const float3 biased = pos + bias * min(1.0f, bias_max / max(length(bias), 1e-6f));
    const float3 g = biased / c.spacing - 0.5f;
    const int3 base = int3(floor(g));
    const float3 alpha = g - float3(base);
    float3 sum = 0.0f, sum2 = 0.0f;
    wsum = 0.0f;
    fresh = 0u;
    uint* state = (uint*)gi.probe_state;
    for (uint i = 0; i < 8; ++i)
    {
        const int3 off = int3(i & 1, (i >> 1) & 1, i >> 2);
        const int3 world = base + off;
        const uint slot = probe_slot_index(probe_slot_from_world(world));
        const uint ps = state[probe_global(cascade, slot)];
        if (ps == 0u) { fresh++; }
        if (ps == 0u || (ps & TAU_GI_PROBE_BURIED) != 0u) { continue; }
        const float3 tri3 = lerp(1.0f - alpha, alpha, float3(off));
        accumulate_probe<TWO>(gi, cascade, slot, probe_position(c, world), pos, biased, n, dir, dir2,
                              tri3.x * tri3.y * tri3.z, sum, sum2, wsum);
    }
    r2 = wsum > 0.0f ? sum2 / wsum : 0.0f;
    return wsum > 0.0f ? sum / wsum : 0.0f;
}

// the finest cascade whose window holds pos (its 2x2x2 neighbourhood), blended into the next coarser one across
// BLEND_BAND probes at the window's edge; outside every cascade the sky, where neither has traced a probe yet the
// GI-off ambient
float3 sample_cascades<let TWO : int>(GiData* gi, float3 pos, float3 n, float3 dir, float3 dir2, float3 v,
                                      float bias_max, bool fade_in, out float3 r2)
{
    const float world_exposure = gi_world_exposure(gi);
    r2 = TWO != 0 ? sky_irradiance_over_pi(dir2) * world_exposure : 0.0f;
    const uint count = min(gi.cascade_count, TAU_GI_CASCADES);
    for (uint c = 0; c < count; ++c)
    {
        const GiCascade cc = gi.cascades[c];
        const float3 g = pos / cc.spacing - 0.5f - float3(cc.origin);
        const float lo = min(g.x, min(g.y, g.z));
        const float hi = max(g.x, max(g.y, g.z));
        if (lo < 0.0f || hi >= float(TAU_GI_PROBE_DIM - 1)) { continue; }
        const float edge = min(lo, float(TAU_GI_PROBE_DIM - 1) - hi);
        float w;
        float3 q;
        uint fresh;
        const float3 r = sample_cascade<TWO>(gi, c, pos, n, dir, dir2, v, bias_max, w, q, fresh);
        float t = saturate(edge / TAU_GI_PROBE_BLEND_BAND);
        // nothing usable here yet: the coarser cascade
        if (w <= 0.0f) { t = 0.0f; }
        uint fresh2 = 8u;
        if (t < 1.0f && c + 1 < count)
        {
            float w2;
            float3 q2;
            const float3 rc = sample_cascade<TWO>(gi, c + 1, pos, n, dir, dir2, v, bias_max, w2, q2, fresh2);
            if (w2 > 0.0f)
            {
                r2 = lerp(q2, q, t);
                return lerp(rc, r, t);
            }
        }
        // none of the probes here traced yet (a start's first frames: the fade-in): the GI-off ambient; buried ones
        // stay black
        if (fade_in && w <= 0.0f && fresh == 8u && fresh2 == 8u)
        {
            const float off = globals.ambient_scale * world_exposure;
            r2 = TWO != 0 ? sky_irradiance_over_pi(dir2) * off : 0.0f;
            return sky_irradiance_over_pi(dir) * off;
        }
        r2 = q;
        return r;
    }
    return sky_irradiance_over_pi(dir) * world_exposure;
}

// at a surface with normal n seen from v (unit, towards the viewer), read towards n
public float3 sample_irradiance(GiData* gi, float3 pos, float3 n, float3 v)
{
    float3 unused;
    return sample_cascades<0>(gi, pos, n, n, 0.0f, v, 1e9f, true, unused);
}

// sample_irradiance for the world data's own bounce: no fade-in ambient (black until traced, as the world data
// starts): a closed room's bounce converges over hundreds of frames and would keep the ambient that long
public float3 sample_irradiance_bounce(GiData* gi, float3 pos, float3 n, float3 v)
{
    float3 unused;
    return sample_cascades<0>(gi, pos, n, n, 0.0f, v, 1e9f, false, unused);
}

// at a surface with normal n seen from v, read towards dir
public float3 sample_irradiance_towards(GiData* gi, float3 pos, float3 n, float3 dir, float3 v)
{
    float3 unused;
    return sample_cascades<0>(gi, pos, n, dir, 0.0f, v, 1e9f, true, unused);
}

// at a surface, and towards dir2 with the same weights (the specular ambient's light) into e_dir2
public float3 sample_irradiance_pair(GiData* gi, float3 pos, float3 n, float3 dir2, float3 v, out float3 e_dir2)
{ return sample_cascades<1>(gi, pos, n, n, dir2, v, 1e9f, true, e_dir2); }

// the finest cascade whose window holds pos, the cascade count outside all
public uint finest_cascade(GiData* gi, float3 pos)
{
    uint c = 0;
    for (; c < gi.cascade_count; ++c)
    {
        const float3 g = pos / gi.cascades[c].spacing - 0.5f - float3(gi.cascades[c].origin);
        if (min(g.x, min(g.y, g.z)) >= 0.0f && max(g.x, max(g.y, g.z)) < float(TAU_GI_PROBE_DIM - 1)) { break; }
    }
    return c;
}
