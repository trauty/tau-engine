// sun visibility from the cascades (sun_shadows.slang renders them): a 5x5-texel PCF in 9 bilinear compare taps with
// a normal offset, half a texel of depth bias and a receiver plane bias; false outside every cascade (the caller
// traces)
module tau_shadow;

import tau_globals;

#include "tau/rhi/shader_shared.h"

public SunCascade sun_cascade(uint c) { return ((SunCascades*)globals.sun_cascades).cascades[c]; }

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
