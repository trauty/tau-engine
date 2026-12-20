// the screen GI's gather texels (gi_screen.h): the pick, the aux and guide words, a pixel's nearest texel
module tau_gi_screen;

__exported import tau_sh;
import tau_gbuffer;
import tau_globals;
import tau_history;
import tau_regions;

#include "tau/rhi/shader_shared.h"

// the pixel of each scale^2 block casting this frame's ray: a 2x2 block walks (0,0) (1,1) (1,0) (0,1), the order that
// keeps consecutive picks apart, a 4x4 block the Bayer order that does the same; another scale its centre
static const uint2 PICK2[4] = { uint2(0, 0), uint2(1, 1), uint2(1, 0), uint2(0, 1) };
static const uint2 PICK4[16] = { uint2(0, 0), uint2(2, 2), uint2(2, 0), uint2(0, 2), uint2(1, 1), uint2(3, 3),
                                 uint2(3, 1), uint2(1, 3), uint2(1, 0), uint2(3, 2), uint2(3, 0), uint2(1, 2),
                                 uint2(0, 1), uint2(2, 3), uint2(2, 1), uint2(0, 3) };

public uint2 gather_pick(uint scale, uint frame)
{
    if (scale == 2u) { return PICK2[frame % 4u]; }
    if (scale == 4u) { return PICK4[frame % 16u]; }
    return uint2(scale / 2u);
}

public uint2 gather_size(uint scale) { return (globals.render_size + scale - 1u) / scale; }

// the texel a pixel reads: its block's
public uint2 gather_texel(uint2 px, uint scale) { return min(px / scale, gather_size(scale) - 1u); }

// f16 device depth | the geometric normal, oct 8:8
public uint guide_pack(float depth, float3 ng)
{
    const uint2 o = uint2(round(saturate(oct_encode(ng) * 0.5f + 0.5f) * 255.0f));
    return half_bits(depth) | (o.x << 16) | (o.y << 24);
}

public float guide_depth(uint g) { return half_value(g); }

public float3 guide_normal(uint g)
{ return oct_decode(float2(float((g >> 16) & 0xFFu), float(g >> 24)) / 255.0f * 2.0f - 1.0f); }

// f16 hit distance (< 0: none) | TAU_GI_SRC_* << 16 | age << 24
public uint aux_pack(float hit_t, uint src, float age)
{ return half_bits(hit_t) | (src << 16) | (uint(clamp(age, 0.0f, 255.0f) + 0.5f) << 24); }

public float aux_hit_t(uint a) { return half_value(a); }
public uint aux_src(uint a) { return (a >> 16) & 0xFFu; }
public float aux_age(uint a) { return float(a >> 24); }

// E / pi of a luma pair's texel towards n (pre-exposed)
public float3 gather_irradiance(uint sh, uint l1, uint2 gp, float3 n)
{ return sh_luma_irradiance_over_pi(getStorageImage(sh) [gp], getStorageImage(l1)[gp].xy, n); }

// the full-res GI's side word: the specular ratio (f16, 0..2), the near-field obscurance (unorm8, 1: open) and the
// moving share (unorm8: of the pixel's gather rays that saw a mover or a changed region, smoothed)
public struct GiSide
{
    public float spec_ratio;
    public float ao;
    public float dyn;
};

// the ratio and the obscurance rounded stochastically by u (in [0, 1)): the history's small steps survive
public uint gi_side_pack(GiSide s, float2 u)
{
    const uint a = uint(saturate(s.ao) * 255.0f + u.y);
    // truncated: rounded, the upscale's x 0.75 decay sticks at 1 / 255 and keeps the history below n_max
    const uint d = uint(saturate(s.dyn) * 255.0f);
    return half_bits(round_half_stochastic(clamp(s.spec_ratio, 0.0f, 2.0f), u.x)) | (a << 16) | (d << 24);
}

public GiSide gi_side_unpack(uint v)
{
    GiSide s;
    s.spec_ratio = half_value(v);
    s.ao = float((v >> 16) & 0xFFu) / 255.0f;
    s.dyn = float(v >> 24) / 255.0f;
    return s;
}

// a mover's pixel: its motion (jitter-free, as the G-buffer's) beyond what the camera alone explains by more than a
// quarter pixel; pclip: the position through last frame's view
public bool gi_on_mover(float3 pos, float4 pclip, float2 motion)
{
    const float2 cam = clip_motion(pclip, mul(globals.view_proj, float4(pos, 1.0f)));
    return length((motion - cam) * float2(globals.render_size)) > 0.25f;
}

// last frame's view of the surface at pos with this frame's motion: its device depth there had it stood still, whether
// it moves, the depth tolerance (looser on a mover)
public struct GiHistory
{
    public float expect;
    public bool mover;
    public float tol;
};

public GiHistory gi_history(float3 pos, float2 motion)
{
    const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    GiHistory h;
    h.expect = pclip.z / pclip.w;
    h.mover = gi_on_mover(pos, pclip, motion);
    h.tol = h.mover ? 0.1f : 0.03f;
    return h;
}

// last frame's full-res G-buffer as the full-res GI's guide (the upscale's history): depth within last.tol of
// last.expect, geometric normals within ~37 deg of ng
public GBufferGuide<false> gi_history_guide(uint prev_depth, uint prev_normal, GiHistory last, float3 ng)
{
    const GBufferGuide<false> g = { getTexture(prev_depth), getStorageImage(prev_normal), last.expect, last.tol, ng,
                                    0.8f };
    return g;
}

// last frame's guide image (guide_pack, 0: sky, no match): its texels' depth within tol of expect, geometric normals
// within ~37 deg of ng
public struct GuideHistory : IHistoryGuide
{
    public RWTexture2D<uint> guide;
    public float expect;
    public float tol;
    public float3 ng;

    public bool accept(int2 q)
    {
        const uint g = guide[q];
        return history_accept(guide_depth(g), guide_normal(g), expect, tol, ng, 0.8f);
    }
}

// the directional occlusion's texels (gi_occlusion.h) at 1 / scale resolution: texel q holds full-res pixel q x scale
public uint2 occlusion_size(uint scale) { return (globals.render_size + scale - 1u) / scale; }

// a texel's weight against a surface at device depth d0 with geometric normal n0 (guide g, 0: sky): 0 beyond
// TAU_GI_DO_DEPTH_REL (reverse depth is 1 / distance up to a constant, the relative test works on it directly)
public float occlusion_weight(float d0, float3 n0, uint g)
{
    const float d = guide_depth(g);
    if (g == 0u || abs(d - d0) > TAU_GI_DO_DEPTH_REL * d0) { return 0.0f; }
    return pow(saturate(dot(n0, guide_normal(g))), TAU_GI_DO_NORMAL_POW);
}

// the visibility at a full-res pixel (1: open): its 4 nearest texels bilinearly, those of the pixel's surface only;
// none of them: the texel of its block. REGIONS: texels of the pixel's region only (regions.h), none: open
public float occlusion_at<let REGIONS : bool>(uint occlusion, uint guide, uint scale, uint2 px, float depth, float3 ng)
{
    RWTexture2D<float4> occ = getStorageImage(occlusion);
    RWTexture2D<uint> gd = getStorageImageUint(guide);
    const int2 last = int2(occlusion_size(scale)) - 1;
    const float2 f = float2(px) / float(scale);
    const int2 q0 = int2(f);
    const float2 fr = f - float2(q0);
    float sum = 0.0f;
    float wsum = 0.0f;
    const uint region = REGIONS ? pixel_region(px) : 0u;
    for (uint i = 0; i < 4; ++i)
    {
        const int2 q = min(q0 + int2(i & 1u, i >> 1u), last);
        const float w = bilinear_weight(i, fr);
        if (w <= 0.0f) { continue; }
        // texel q holds pixel q x scale
        if (REGIONS && pixel_region(min(uint2(q) * scale, globals.render_size - 1u)) != region) { continue; }
        const float wg = w * occlusion_weight(depth, ng, gd[q]);
        sum += occ[q].r * wg;
        wsum += wg;
    }
    if (REGIONS && wsum <= 1e-3f &&
        pixel_region(min(uint2(min(q0, last)) * scale, globals.render_size - 1u)) != region)
    {
        return 1.0f;
    }
    return wsum > 1e-3f ? sum / wsum : occ[min(q0, last)].r;
}

// the diffuse GI's factor at a visibility
public float occlusion_diffuse(float vis) { return 1.0f - TAU_GI_DO_STRENGTH * (1.0f - vis); }
