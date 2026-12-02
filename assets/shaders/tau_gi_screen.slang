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
{ return sh_luma_irradiance_over_pi(getStorageImage(sh)[gp], getStorageImage(l1)[gp].xy, n); }
