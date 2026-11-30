// sun visibility from the cascades (sun_shadows.slang renders them), false outside every cascade (the caller traces):
//   sun_shadow_pcf: 5x5 texels in 9 bilinear compare taps
//   sun_shadow_pcss: a blocker search gives the mean blocker distance, the penumbra's half width is that distance x
//     tan(the sun's angular radius); both steps take rotated Poisson taps, each a 2x2 gather; the atlas's min / max
//     pyramid decides fully lit and fully shadowed lookups without taps (exact)
// both with a normal offset, half a texel of depth bias and a receiver plane bias
module tau_shadow;

import tau_globals;

#include "tau/rhi/shader_shared.h"

public SunCascade sun_cascade(uint c) { return ((SunCascades*)globals.sun_cascades).cascades[c]; }

public static const float2 POISSON16[16] = {
    float2(-0.94201624f, -0.39906216f), float2(0.94558609f, -0.76890725f), float2(-0.09418410f, -0.92938870f),
    float2(0.34495938f, 0.29387760f),   float2(-0.91588581f, 0.45771432f), float2(-0.81544232f, -0.87912464f),
    float2(-0.38277543f, 0.27676845f),  float2(0.97484398f, 0.75648379f),  float2(0.44323325f, -0.97511554f),
    float2(0.53742981f, -0.47373420f),  float2(-0.26496911f, -0.41893023f), float2(0.79197514f, 0.19090188f),
    float2(-0.24188840f, 0.99706507f),  float2(-0.81409955f, 0.91437590f), float2(0.19984126f, 0.78641367f),
    float2(0.14383161f, -0.14100790f)
};
// the texels a disc of POISSON16 x r gathers reach from its centre: r x the longest tap + a gather's 1.5 texels
static const float POISSON16_REACH = 1.24f;

// the receiver plane's depth slope in cascade clip space, dz = dot(grad, d_clip.xy): each tap compares against the
// plane at its own offset (a wide kernel on a sloped receiver otherwise finds the receiver itself)
float2 receiver_plane_grad(float4x4 m, float3 ng, float max_grad)
{
    const float3 t1 = normalize(cross(ng, abs(ng.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f)));
    const float3 t2 = cross(ng, t1);
    const float3 c1 = mul((float3x3)m, t1);
    const float3 c2 = mul((float3x3)m, t2);
    const float det = c1.x * c2.y - c1.y * c2.x;
    if (abs(det) < 1e-12f) { return 0.0f; }
    const float2 g = float2(c1.z * c2.y - c2.z * c1.y, c1.x * c2.z - c2.x * c1.z) / det;
    return clamp(g, -max_grad, max_grad);
}

// the first cascade whose drawn rect (inset by border uv) holds pos, -1: none; q: the offset position in its clip space
public int sun_cascade_at(float3 pos, float3 ng, float border, out float4 q)
{
    q = 0.0f;
    if (globals.sun_cascades == 0u) { return -1; }
    for (uint c = 0; c < TAU_SUN_CASCADES; c++)
    {
        const SunCascade sc = sun_cascade(c);
        q = mul(sc.view_proj, float4(pos + ng * sc.info.x, 1.0f));
        const float2 uv = q.xy * 0.5f + 0.5f;
        if (any(uv < sc.rect.xy + border) || any(uv > sc.rect.zw - border) || q.z <= 0.0f || q.z >= 1.0f) { continue; }
        return int(c);
    }
    return -1;
}

// optimized PCF (Castano 2013): 5x5 texels in 9 bilinear taps, each one gather compared and weighted by hand;
// jitter: a sub texel offset per pixel and frame, only where TAA integrates it
public bool sun_shadow_pcf(float3 pos, float3 ng, float2 jitter, out float vis)
{
    vis = 1.0f;
    const float res = float(globals.sun_shadow_res);
    const float texel_ndc = 2.0f / res;
    float4 q;
    const int ci = sun_cascade_at(pos, ng, 4.0f / res, q);
    if (ci < 0) { return false; }
    const uint c = uint(ci);
    const SunCascade sc = sun_cascade(c);
    const float2 uv = q.xy * 0.5f + 0.5f;
    const float z = q.z - 0.5f * sc.info.x / sc.info.y;
    const float2 grad = receiver_plane_grad(sc.view_proj, ng, 5.0f * (0.5f * res * sc.info.x) / sc.info.y) * texel_ndc;
    // texel coordinates in the 2x2 atlas, the cascade's quadrant added
    const float atlas_res = 2.0f * res;
    const float2 tc = (uv + float2(float(c & 1u), float(c >> 1u))) * res + jitter;
    float2 cb = floor(tc + 0.5f);
    const float2 s = tc + 0.5f - cb;
    cb -= 0.5f;
    const float2 w0 = 4.0f - 3.0f * s;
    const float2 w2 = 1.0f + 3.0f * s;
    const float2 o0 = (3.0f - 2.0f * s) / w0 - 2.0f;
    const float2 o1 = (3.0f + s) / 7.0f;
    const float2 o2 = s / w2 + 2.0f;
    const float2 ws[3] = { w0, float2(7.0f), w2 };
    const float2 os[3] = { o0, o1, o2 };
    Texture2D atlas = getTexture(globals.sun_atlas);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    float sum = 0.0f;
    for (uint j = 0; j < 3; j++)
    {
        for (uint i = 0; i < 3; i++)
        {
            // the tap in texels from the cell's corner
            const float2 t = cb + float2(os[i].x, os[j].y);
            const float2 tf = t - 0.5f;
            const float2 fr = tf - floor(tf);
            const float4 d = atlas.GatherRed(smp, (floor(tf) + 1.0f) / atlas_res);
            const float zt = z + dot(grad, t - tc);
            // x (0,1), y (1,1), z (1,0), w (0,0)
            const float4 l = float4(d >= zt);
            const float b = lerp(lerp(l.w, l.z, fr.x), lerp(l.x, l.y, fr.x), fr.y);
            sum += ws[i].x * ws[j].y * b;
        }
    }
    vis = sum / 144.0f;
    return true;
}

// the depth range of every atlas texel within reach texels of tc (atlas texels): the 2x2 cells of the finest pyramid
// level whose cell spans the reach's diameter; false: wider than the coarsest cell
bool sun_minmax(uint minmax, float2 tc, float reach, out float lo, out float hi)
{
    lo = 0.0f;
    hi = 1.0f;
    uint level = 0;
    while (float(TAU_SUN_MINMAX_CELL << level) < 2.0f * reach)
    {
        if (++level == TAU_SUN_MINMAX_LEVELS) { return false; }
    }
    Texture2D mm = getTexture(minmax);
    uint2 size;
    uint levels;
    mm.GetDimensions(level, size.x, size.y, levels);
    const int2 last = int2(size) - 1;
    const int2 c0 = clamp(int2(floor((tc - reach) / float(TAU_SUN_MINMAX_CELL << level))), 0, last);
    const int2 c1 = min(c0 + 1, last);
    const float2 m00 = mm.Load(int3(c0, int(level))).rg;
    const float2 m10 = mm.Load(int3(c1.x, c0.y, int(level))).rg;
    const float2 m01 = mm.Load(int3(c0.x, c1.y, int(level))).rg;
    const float2 m11 = mm.Load(int3(c1, int(level))).rg;
    lo = min(min(m00.x, m10.x), min(m01.x, m11.x));
    hi = max(max(m00.y, m10.y), max(m01.y, m11.y));
    return true;
}

// noise.x rotates the taps per pixel and frame (the filter pass's history averages them); width: the penumbra's full
// width in metres, 0 where no blocker was found; minmax: the pyramid's sampled id, 0: no early-out; need_width: a
// fully shadowed lookup still searches its blockers for the width
public bool sun_shadow_pcss(float3 pos, float3 ng, float2 noise, uint minmax, bool need_width, out float vis,
                            out float width)
{
    vis = 1.0f;
    width = 0.0f;
    const float res = float(globals.sun_shadow_res);
    const float cos_sun = globals.sun_cos;
    const float tan_sun = sqrt(max(1.0f - cos_sun * cos_sun, 0.0f)) / max(cos_sun, 1e-4f);
    const float texel_uv = 0.5f / res;
    const float texel_ndc = 2.0f / res;
    float4 q;
    const int ci = sun_cascade_at(pos, ng, (TAU_SUN_SHADOW_MAX_RADIUS + 2.0f) / res, q);
    if (ci < 0) { return false; }
    const uint c = uint(ci);
    const SunCascade sc = sun_cascade(c);
    const float a = noise.x * 6.2831853f;
    const float2x2 rot = float2x2(cos(a), -sin(a), sin(a), cos(a));
    Texture2D atlas = getTexture(globals.sun_atlas);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 base = (q.xy * 0.5f + 0.5f + float2(float(c & 1u), float(c >> 1u))) * 0.5f;
    const float z = q.z - 0.5f * sc.info.x / sc.info.y;
    // world slope capped at 5 (~79 degrees): clip z spans info.y metres, clip xy res x texel / 2 per unit
    const float2 grad = receiver_plane_grad(sc.view_proj, ng, 5.0f * (0.5f * res * sc.info.x) / sc.info.y) * texel_ndc;
    // the blocker search over the largest penumbra considered (casters up to TAU_SUN_SHADOW_MAX_BLOCKER above)
    const float search = clamp(tan_sun * TAU_SUN_SHADOW_MAX_BLOCKER / sc.info.x, 1.5f, TAU_SUN_SHADOW_MAX_RADIUS);

    // every texel in reach in front of the receiver (each tap's plane depth included): no blocker; every texel up to
    // the widest filter behind it: every tap blocked
    bool shadowed = false;
    if (minmax != 0u)
    {
        const float2 tc = base * (2.0f * res);
        const float g = abs(grad.x) + abs(grad.y);
        const float reach_s = search * POISSON16_REACH + 1.5f;
        float lo, hi;
        if (sun_minmax(minmax, tc, reach_s, lo, hi) && lo >= z + g * reach_s) { return true; }
        const float reach_f = TAU_SUN_SHADOW_MAX_RADIUS * POISSON16_REACH + 1.5f;
        if (sun_minmax(minmax, tc, reach_f, lo, hi) && hi < z - g * reach_f)
        {
            vis = 0.0f;
            if (!need_width) { return true; }
            shadowed = true;
        }
    }

    // 8 of the 16 taps (every other one, so the disc stays covered): the search only needs the mean blocker depth
    float bsum = 0.0f;
    float bcnt = 0.0f;
    for (uint i = 0; i < 16; i += 2)
    {
        const float2 o = mul(rot, POISSON16[i]) * search;
        const float zt = z + dot(grad, o);
        const float4 d = atlas.GatherRed(smp, base + o * texel_uv);
        const float4 b = float4(d < zt);
        bsum += dot(zt - d, b);
        bcnt += b.x + b.y + b.z + b.w;
    }
    if (bcnt == 0.0f) { return true; }
    // the penumbra's half width = the distance to the mean blocker x tan(the sun's angular radius)
    const float d_blk = bsum / bcnt * sc.info.y;
    const float radius = clamp(tan_sun * d_blk / sc.info.x, 1.0f, TAU_SUN_SHADOW_MAX_RADIUS);
    width = 2.0f * radius * sc.info.x;
    if (shadowed) { return true; }
    float lit = 0.0f;
    for (uint i = 0; i < 16; i++)
    {
        const float2 o = mul(rot, POISSON16[i]) * radius;
        const float4 d = atlas.GatherRed(smp, base + o * texel_uv);
        lit += dot(float4(d >= z + dot(grad, o)), 0.25f);
    }
    vis = lit / 16.0f;
    return true;
}
