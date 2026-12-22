// the probes' atlases (shader_shared.h TAU_GI_ATLAS_*, TAU_GI_VOLUME_*) and the irradiance lookup over the local
// volumes and the cascades: E / pi x the world exposure (diffuse = albedo x value)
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

// dir inside the tile interior at tile of an atlas of size texels (the border makes bilinear seamless)
public float2 tile_uv(uint2 tile, float2 size, float3 dir)
{
    const float2 texel = float2(tile) + 1.0f + (oct_encode(dir) * 0.5f + 0.5f) * float(TAU_GI_PROBE_OCT);
    return texel / size;
}

// dir inside a cascade probe's tile interior
public float2 probe_atlas_uv(uint cascade, uint slot, float3 dir)
{ return tile_uv(probe_tile_origin(cascade, slot), float2(TAU_GI_ATLAS_WIDTH, TAU_GI_ATLAS_HEIGHT), dir); }

// texel t (0..OCT-1) of a tile interior
public float3 probe_texel_dir(uint2 t)
{ return oct_decode((float2(t) + 0.5f) / float(TAU_GI_PROBE_OCT) * 2.0f - 1.0f); }

float4 atlas(uint id, float2 uv) { return getTexture(id).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f); }

float sq(float x) { return x * x; }

// an atlas: its sampled ids and size in texels
struct AtlasRef
{
    uint irr;
    uint vis;
    float2 size;
}

// one probe's weight (smooth back face, Chebyshev visibility, small weights crushed) x trilinear; n 0 in free space;
// reads each of dirs with that weight
void accumulate_probe<let N : int>(AtlasRef a, uint2 tile, float3 ppos, float3 pos, float3 biased, float3 n,
                                   float3 dirs[N], float tri, inout float3 sums[N], inout float wsum)
{
    const float3 to_probe = normalize(ppos - pos);
    float w = sq((dot(to_probe, n) + 1.0f) * 0.5f) + 0.2f;

    const float3 d = biased - ppos;
    const float dist = length(d);
    const float2 m = atlas(a.vis, tile_uv(tile, a.size, d / max(dist, 1e-4f))).rg;
    if (dist > m.x)
    {
        const float var = abs(m.x * m.x - m.y);
        const float cheb = var / (var + sq(dist - m.x));
        w *= max(cheb * cheb * cheb, 0.05f);
    }
    w = max(w, 1e-6f);
    if (w < 0.2f) { w *= w * w / (0.2f * 0.2f); }
    w *= tri;

    [ForceUnroll]
    for (int k = 0; k < N; ++k) { sums[k] += atlas(a.irr, tile_uv(tile, a.size, dirs[k])).rgb * w; }
    wsum += w;
}

// trilinear over the 8 probes around the offset point towards each of dirs into e; never-traced (counted in fresh)
// and buried ones skipped
void sample_cascade<let N : int>(GiData* gi, uint cascade, float3 pos, float3 n, float3 dirs[N], float3 v,
                                 float bias_max, out float wsum, out uint fresh, out float3 e[N])
{
    const GiCascade c = gi.cascades[cascade];
    const float3 bias = (n * TAU_GI_PROBE_NORMAL_BIAS + v * TAU_GI_PROBE_VIEW_BIAS) * c.spacing;
    const float3 biased = pos + bias * min(1.0f, bias_max / max(length(bias), 1e-6f));
    const float3 g = biased / c.spacing - 0.5f;
    const int3 base = int3(floor(g));
    const float3 alpha = g - float3(base);
    float3 sums[N];
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { sums[k] = 0.0f; }
    wsum = 0.0f;
    fresh = 0u;
    uint* state = (uint*)gi.probe_state;
    const AtlasRef a = {gi.irr_sampled, gi.vis_sampled, float2(TAU_GI_ATLAS_WIDTH, TAU_GI_ATLAS_HEIGHT)};
    for (uint i = 0; i < 8; ++i)
    {
        const int3 off = int3(i & 1, (i >> 1) & 1, i >> 2);
        const int3 world = base + off;
        const uint slot = probe_slot_index(probe_slot_from_world(world));
        const uint ps = state[probe_global(cascade, slot)];
        if (ps == 0u) { fresh++; }
        if (ps == 0u || (ps & TAU_GI_PROBE_BURIED) != 0u) { continue; }
        const float3 tri3 = lerp(1.0f - alpha, alpha, float3(off));
        accumulate_probe<N>(a, probe_tile_origin(cascade, slot), probe_position(c, world), pos, biased, n, dirs,
                            tri3.x * tri3.y * tri3.z, sums, wsum);
    }
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { e[k] = wsum > 0.0f ? sums[k] / wsum : 0.0f; }
}

// the sky's E / pi towards each of dirs x scale
void sky_dirs<let N : int>(float3 dirs[N], float scale, out float3 e[N])
{
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { e[k] = sky_irradiance_over_pi(dirs[k]) * scale; }
}

// the finest cascade whose window holds pos (its 2x2x2 neighbourhood), blended into the next coarser one across
// BLEND_BAND probes at the window's edge; outside every cascade the sky, where neither has traced a probe yet the
// GI-off ambient
void sample_cascades<let N : int>(GiData* gi, float3 pos, float3 n, float3 dirs[N], float3 v, float bias_max,
                                  bool fade_in, out float3 e[N])
{
    const float world_exposure = gi_world_exposure(gi);
    // the sky towards the directions after the first up front (taken only where needed, DirectLight's medium
    // kernels ran ~25 % slower: register allocation)
    [ForceUnroll]
    for (int k = 1; k < N; ++k) { e[k] = sky_irradiance_over_pi(dirs[k]) * world_exposure; }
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
        uint fresh;
        float3 r[N];
        sample_cascade<N>(gi, c, pos, n, dirs, v, bias_max, w, fresh, r);
        float t = saturate(edge / TAU_GI_PROBE_BLEND_BAND);
        // nothing usable here yet: the coarser cascade
        if (w <= 0.0f) { t = 0.0f; }
        uint fresh2 = 8u;
        if (t < 1.0f && c + 1 < count)
        {
            float w2;
            float3 rc[N];
            sample_cascade<N>(gi, c + 1, pos, n, dirs, v, bias_max, w2, fresh2, rc);
            if (w2 > 0.0f)
            {
                [ForceUnroll]
                for (int k = 0; k < N; ++k) { e[k] = lerp(rc[k], r[k], t); }
                return;
            }
        }
        // none of the probes here traced yet (a start's first frames: the fade-in): the GI-off ambient; buried ones
        // stay black
        if (fade_in && w <= 0.0f && fresh == 8u && fresh2 == 8u)
        {
            sky_dirs<N>(dirs, globals.ambient_scale * world_exposure, e);
            return;
        }
        e = r;
        return;
    }
    e[0] = sky_irradiance_over_pi(dirs[0]) * world_exposure;
}

// trilinear over a local volume's 8 probes around the offset point towards each of dirs into e, outside its hull
// clamped to the border cell (a room's volume owns its walls at the faces); never-traced and buried ones skipped
void sample_volume<let N : int>(GiVolume* vp, float3 pos, float3 n, float3 dirs[N], float3 v, float bias_max,
                                out float wsum, out float3 e[N])
{
    const uint3 dims = vp.dims;
    const float3 bias = (n * TAU_GI_PROBE_NORMAL_BIAS + v * TAU_GI_PROBE_VIEW_BIAS) * vp.spacing;
    const float3 biased = pos + bias * min(1.0f, bias_max / max(length(bias), 1e-6f));
    const float3 g = volume_to_grid(vp, biased) - 0.5f;
    const int3 base = clamp(int3(floor(g)), int3(0), int3(dims) - 2);
    const float3 alpha = saturate(g - float3(base));
    float3 sums[N];
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { sums[k] = 0.0f; }
    wsum = 0.0f;
    uint* state = (uint*)vp.state;
    const AtlasRef a = {vp.irr_sampled, vp.vis_sampled, float2(volume_atlas_size(dims))};
    for (uint i = 0; i < 8; ++i)
    {
        const int3 off = int3(i & 1, (i >> 1) & 1, i >> 2);
        const uint3 c = uint3(base + off);
        const uint slot = volume_slot_index(dims, c);
        const uint ps = state[slot];
        if (ps == 0u || (ps & TAU_GI_PROBE_BURIED) != 0u) { continue; }
        const float3 tri3 = lerp(1.0f - alpha, alpha, float3(off));
        accumulate_probe<N>(a, volume_tile_origin(slot), volume_to_world(vp, float3(c) + 0.5f), pos, biased, n,
                            dirs, tri3.x * tri3.y * tri3.z, sums, wsum);
    }
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { e[k] = wsum > 0.0f ? sums[k] / wsum : 0.0f; }
}

// a local volume's weight at pos: 1 inside its box, falling to 0 over TAU_GI_VOLUME_BLEND_BAND grid steps outside
public float volume_weight(GiVolume* v, float3 pos)
{
    const float3 g = volume_to_grid(v, pos);
    const float3 out = max(max(-g, g - float3(v.dims)), 0.0f);
    return saturate(1.0f - max(max(out.x, out.y), out.z) / TAU_GI_VOLUME_BLEND_BAND);
}

// the local volume reading pos: the highest weight, at equal weight the finer one; ~0u: none
public uint winning_volume(GiData* gi, float3 pos, out float weight)
{
    weight = 0.0f;
    uint best = ~0u;
    float best_spacing = 0.0f;
    for (uint k = 0; k < gi.volume_count; ++k)
    {
        GiVolume* v = gi_volume(gi, k);
        const float t = volume_weight(v, pos);
        if (t <= 0.0f || t < weight) { continue; }
        const float spacing = v.spacing;
        if (t > weight || spacing < best_spacing)
        {
            weight = t;
            best = k;
            best_spacing = spacing;
        }
    }
    return best;
}

// the winning local volume where it holds traced probes (blended into the cascades in its band), else the cascades;
// towards each of dirs into e, one walk over the probes (their weights do not depend on the direction)
void sample_world<let N : int>(GiData* gi, float3 pos, float3 n, float3 dirs[N], float3 v, float bias_max,
                               bool fade_in, out float3 e[N])
{
    float t = 0.0f;
    const uint best = gi.volume_count > 0u ? winning_volume(gi, pos, t) : ~0u;
    if (best != ~0u)
    {
        float w;
        float3 r[N];
        sample_volume<N>(gi_volume(gi, best), pos, n, dirs, v, bias_max, w, r);
        if (w > 0.0f)
        {
            if (t >= 1.0f)
            {
                e = r;
                return;
            }
            float3 rc[N];
            sample_cascades<N>(gi, pos, n, dirs, v, bias_max, fade_in, rc);
            [ForceUnroll]
            for (int k = 0; k < N; ++k) { e[k] = lerp(rc[k], r[k], t); }
            return;
        }
    }
    sample_cascades<N>(gi, pos, n, dirs, v, bias_max, fade_in, e);
}

// sample_world towards one direction
float3 sample_world1(GiData* gi, float3 pos, float3 n, float3 dir, float3 v, float bias_max, bool fade_in)
{
    float3 dirs[1] = { dir };
    float3 e[1];
    sample_world<1>(gi, pos, n, dirs, v, bias_max, fade_in, e);
    return e[0];
}

// at a surface with normal n seen from v (unit, towards the viewer), read towards n
public float3 sample_irradiance(GiData* gi, float3 pos, float3 n, float3 v)
{ return sample_world1(gi, pos, n, n, v, 1e9f, true); }

// sample_irradiance with the lookup's offset towards n and v shortened to bias_max metres (a short ray's free
// distance: the offset never crosses nearby geometry)
public float3 sample_irradiance_clipped(GiData* gi, float3 pos, float3 n, float3 v, float bias_max)
{ return sample_world1(gi, pos, n, n, v, bias_max, true); }

// at a surface with normal n seen from v, read towards dir
public float3 sample_irradiance_towards(GiData* gi, float3 pos, float3 n, float3 dir, float3 v)
{ return sample_world1(gi, pos, n, dir, v, 1e9f, true); }

// sample_irradiance_towards with the offset clipped as sample_irradiance_clipped (a ray hit's ambient towards dir)
public float3 sample_irradiance_towards_clipped(GiData* gi, float3 pos, float3 n, float3 dir, float3 v, float bias_max)
{ return sample_world1(gi, pos, n, dir, v, bias_max, true); }

// sample_irradiance_towards for the world data's own bounce (a cache cell's ambient): no fade-in ambient (black until
// traced, as the world data starts): a closed room's bounce converges over hundreds of frames and would keep the
// ambient that long
public float3 sample_irradiance_bounce_towards(GiData* gi, float3 pos, float3 n, float3 dir, float3 v)
{ return sample_world1(gi, pos, n, dir, v, 1e9f, false); }

// at a surface, and towards dir2 with the same weights (the specular ambient's light) into e_dir2
public float3 sample_irradiance_pair(GiData* gi, float3 pos, float3 n, float3 dir2, float3 v, out float3 e_dir2)
{
    float3 dirs[2] = { n, dir2 };
    float3 e[2];
    sample_world<2>(gi, pos, n, dirs, v, 1e9f, true, e);
    e_dir2 = e[1];
    return e[0];
}

// in free space (no back-face term, no normal offset) seen from v: towards +x, +y, +z into e_pos and -x, -y, -z into
// e_neg, one walk over the probes
public void sample_irradiance_axes(GiData* gi, float3 pos, float3 v, out float3 e_pos[3], out float3 e_neg[3])
{
    float3 dirs[6] = { float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f),
                       float3(-1.0f, 0.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), float3(0.0f, 0.0f, -1.0f) };
    float3 e[6];
    sample_world<6>(gi, pos, 0.0f, dirs, v, 1e9f, true, e);
    [ForceUnroll]
    for (int a = 0; a < 3; ++a)
    {
        e_pos[a] = e[a];
        e_neg[a] = e[a + 3];
    }
}

// none of cascade c's 8 probes around pos was traced yet
bool untraced(GiData* gi, uint c, float3 pos)
{
    const int3 base = int3(floor(pos / gi.cascades[c].spacing - 0.5f));
    uint* state = (uint*)gi.probe_state;
    for (uint i = 0; i < 8; ++i)
    {
        const int3 off = int3(i & 1, (i >> 1) & 1, i >> 2);
        if (state[probe_global(c, probe_slot_index(probe_slot_from_world(base + off)))] != 0u) { return false; }
    }
    return true;
}

// the far field's cascade: the finest whose window holds pos (the next coarser one at the window's outer edge);
// trilinear over its 8 probes (never-traced and buried ones skipped), no back-face term, no offset; a hard Chebyshev
// visibility in the TAU_GI_FAR_VIS_CASCADES finest; read towards dir, x the world exposure. Outside every cascade the
// sky's E / pi, black where no probe counts. fade_in: where none of the 8 was traced yet (a start, a cut) the next
// coarser cascade, the GI-off ambient where none was
float3 far_cascades(GiData* gi, float3 pos, float3 dir, bool fade_in)
{
    const uint count = min(gi.cascade_count, TAU_GI_CASCADES);
    int c = -1;
    for (uint k = 0; k < count && c < 0; ++k)
    {
        const GiCascade cc = gi.cascades[k];
        const float3 g = pos / cc.spacing - 0.5f - float3(cc.origin);
        if (all(g >= 0.0f) && all(g < float(TAU_GI_PROBE_DIM - 1))) { c = int(k); }
    }
    if (c < 0) { return sky_irradiance_over_pi(dir) * gi_world_exposure(gi); }
    {
        const GiCascade cc = gi.cascades[c];
        const float3 u = saturate((pos / cc.spacing - float3(cc.origin)) / float(TAU_GI_PROBE_DIM));
        const float3 e = abs(u * (1.0f + 1.0f / float(TAU_GI_PROBE_DIM)) * 2.0f - 1.0f);
        if (saturate(pow(max(e.x, max(e.y, e.z)), 4.0f)) >= 1.0f && uint(c) + 1u < count) { c += 1; }
    }
    if (fade_in)
    {
        while (uint(c) < count && untraced(gi, uint(c), pos)) { c += 1; }
        if (uint(c) >= count) { return sky_irradiance_over_pi(dir) * globals.ambient_scale * gi_world_exposure(gi); }
    }
    const GiCascade cc = gi.cascades[c];
    const float3 g = pos / cc.spacing - 0.5f;
    const int3 base = int3(floor(g));
    const float3 a = g - float3(base);
    const bool vis = uint(c) < TAU_GI_FAR_VIS_CASCADES;
    uint* state = (uint*)gi.probe_state;
    float3 sum = 0.0f;
    float wsum = 0.0f;
    [unroll]
    for (uint i = 0; i < 8; ++i)
    {
        const int3 off = int3(i & 1, (i >> 1) & 1, i >> 2);
        const uint slot = probe_slot_index(probe_slot_from_world(base + off));
        const uint ps = state[probe_global(uint(c), slot)];
        const float3 t3 = lerp(1.0f - a, a, float3(off));
        float w = (ps == 0u || (ps & TAU_GI_PROBE_BURIED) != 0u) ? 0.0f : t3.x * t3.y * t3.z;
        const float3 d = pos - probe_position(cc, base + off);
        const float dist = length(d);
        if (vis)
        {
            const float2 m = atlas(gi.vis_sampled, probe_atlas_uv(uint(c), slot, d / max(dist, 1e-6f))).rg;
            if (dist > m.x)
            {
                const float var = saturate(m.y - m.x * m.x + 1e-5f);
                w *= pow(var / (var + sq(dist - m.x)), 1000000.0f);
            }
        }
        sum += atlas(gi.irr_sampled, probe_atlas_uv(uint(c), slot, dir)).rgb * w;
        wsum += w;
    }
    return wsum > 0.0f ? sum / wsum : 0.0f;
}

// how far a traced ray goes before the probes take over: TAU_GI_HANDOFF_SPACINGS spacings of the finest cascade
// holding pos (a cascade resolves nothing smaller than its spacing; outside every cascade the coarsest's)
public float probe_handoff(GiData* gi, float3 pos)
{
    const uint count = min(gi.cascade_count, TAU_GI_CASCADES);
    float spacing = 0.0f;
    for (uint k = 0; k < count; ++k)
    {
        const GiCascade cc = gi.cascades[k];
        spacing = cc.spacing;
        const float3 g = pos / cc.spacing - 0.5f - float3(cc.origin);
        if (all(g >= 0.0f) && all(g < float(TAU_GI_PROBE_DIM - 1))) { break; }
    }
    return TAU_GI_HANDOFF_SPACINGS * spacing;
}

// how far in front of its hit a ray reads the probes for a surface without a cache cell (handoff: probe_handoff at its
// origin): half a spacing, at most half the ray, so in the free space it crossed
public float hit_backoff(float handoff, float t) { return 0.5f * min(handoff / TAU_GI_HANDOFF_SPACINGS, t); }

// the far field at a point in free space (where the gather's rays end, or hit_backoff in front of a hit): the winning
// local volume where it holds traced probes (no back-face term, no offset), blended into the cascades over its band as
// sample_world does, else far_cascades (fade_in there)
public float3 sample_irradiance_far(GiData* gi, float3 pos, float3 dir, bool fade_in)
{
    float t = 0.0f;
    float3 r[1] = { 0.0f };
    const uint best = gi.volume_count > 0u ? winning_volume(gi, pos, t) : ~0u;
    if (best != ~0u)
    {
        float w;
        const float3 dirs[1] = { dir };
        sample_volume<1>(gi_volume(gi, best), pos, 0.0f, dirs, 0.0f, 0.0f, w, r);
        if (w <= 0.0f) { t = 0.0f; }
    }
    if (t >= 1.0f) { return r[0]; }
    const float3 c = far_cascades(gi, pos, dir, fade_in);
    return t > 0.0f ? lerp(c, r[0], t) : c;
}
