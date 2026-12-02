// the screen GI's gather texels (gi_screen.h): the pick, the aux and guide words, a pixel's nearest texel
module tau_gi_screen;

__exported import tau_sh;
import tau_gbuffer;
import tau_globals;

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
    return (f32tof16(depth) & 0xFFFFu) | (o.x << 16) | (o.y << 24);
}

public float guide_depth(uint g) { return f16tof32(g & 0xFFFFu); }

public float3 guide_normal(uint g)
{ return oct_decode(float2(float((g >> 16) & 0xFFu), float(g >> 24)) / 255.0f * 2.0f - 1.0f); }

// f16 hit distance (< 0: none) | TAU_GI_SRC_* << 16 | age << 24
public uint aux_pack(float hit_t, uint src, float age)
{ return (f32tof16(hit_t) & 0xFFFFu) | (src << 16) | (uint(clamp(age, 0.0f, 255.0f) + 0.5f) << 24); }

public float aux_hit_t(uint a) { return f16tof32(a & 0xFFFFu); }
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

public uint gi_side_pack(GiSide s)
{
    const uint a = uint(round(saturate(s.ao) * 255.0f));
    const uint d = uint(round(saturate(s.dyn) * 255.0f));
    return (f32tof16(clamp(s.spec_ratio, 0.0f, 2.0f)) & 0xFFFFu) | (a << 16) | (d << 24);
}

public GiSide gi_side_unpack(uint v)
{
    GiSide s;
    s.spec_ratio = f16tof32(v & 0xFFFFu);
    s.ao = float((v >> 16) & 0xFFu) / 255.0f;
    s.dyn = float(v >> 24) / 255.0f;
    return s;
}

// a mover's pixel: its motion (jitter-free, as the G-buffer's) beyond what the camera alone explains by more than a
// quarter pixel; pclip: the position through last frame's view
public bool gi_on_mover(float3 pos, float4 pclip, float2 motion)
{
    const float4 cclip = mul(globals.view_proj, float4(pos, 1.0f));
    const float2 cam = (pclip.xy / pclip.w - cclip.xy / cclip.w) * 0.5f -
                       (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
    return length((motion - cam) * float2(globals.render_size)) > 0.25f;
}

// last frame's history texel q of a surface at expect (last frame's device depth) with geometric normal ng: depth
// within tol (relative), normals within ~37 deg
public bool gi_history_match(float pd, float3 pn, float expect, float tol, float3 ng)
{ return pd > 0.0f && abs(pd - expect) <= tol * expect && dot(pn, ng) >= 0.8f; }

// a bilinear tap's weight, i in 0..3 over (0,0) (1,0) (0,1) (1,1)
public float bilinear_weight(uint i, float2 fr)
{ return ((i & 1u) != 0u ? fr.x : 1.0f - fr.x) * ((i >> 1u) != 0u ? fr.y : 1.0f - fr.y); }
