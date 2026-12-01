// the sky by direction: the constant sky_radiance, or the HDRI's normalised cube x sky_radiance (sky.slang derives its
// prefiltered cube and SH); raw radiance, the callers apply the exposure
module tau_sky;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// world to the HDRI's cube: the inverse of its yaw
public float3 sky_dir(float3 d)
{
    const float2 r = globals.sky_rotation;
    return float3(r.x * d.x - r.y * d.z, d.y, r.y * d.x + r.x * d.z);
}

// along d, over a footprint `angle` radians wide (its mip)
public float3 sky_radiance(float3 d, float angle)
{
    if (globals.sky_cube == 0u) { return globals.sky_radiance.rgb; }
    const float lod = max(log2(max(angle, 1e-8f) / globals.sky_texel_angle), 0.0f);
    return getTextureCube(globals.sky_cube).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), sky_dir(d), lod).rgb *
           globals.sky_radiance.rgb;
}

// what the view sees through this pixel with nothing in front
public float3 sky_background(uint2 pixel)
{
    const float2 uv = (float2(pixel) + 0.5f) * globals.inv_render_size;
    // the pixel's ray and its neighbour's: its footprint
    const float4 a = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, 1.0f, 1.0f));
    const float4 b = mul(globals.inv_view_proj_rel,
                         float4((uv + float2(globals.inv_render_size.x, 0.0f)) * 2.0f - 1.0f, 1.0f, 1.0f));
    const float3 d = normalize(a.xyz / a.w);
    return sky_radiance(d, length(normalize(b.xyz / b.w) - d));
}

// E(n) / pi: x albedo is the diffuse light the sky gives a surface facing n
public float3 sky_irradiance_over_pi(float3 n)
{
    if (globals.sky_cube == 0u) { return globals.sky_radiance.rgb; }
    const SkySH sh = getBufferAs<SkySH>(globals.sky_sh)[0];
    const float3 d = sky_dir(n);
    float3 e = sh.c[0].rgb * 0.282095f;
    e += (sh.c[1].rgb * d.y + sh.c[2].rgb * d.z + sh.c[3].rgb * d.x) * 0.488603f;
    e += (sh.c[4].rgb * (d.x * d.y) + sh.c[5].rgb * (d.y * d.z) + sh.c[7].rgb * (d.x * d.z)) * 1.092548f;
    e += sh.c[6].rgb * (0.315392f * (3.0f * d.z * d.z - 1.0f));
    e += sh.c[8].rgb * (0.546274f * (d.x * d.x - d.y * d.y));
    // L2 rings below zero opposite a sun
    return max(e, 0.0f) * globals.sky_radiance.rgb;
}

// through a GGX lobe of this roughness around d (the split sum's prefiltered light)
public float3 sky_specular(float3 d, float roughness)
{
    if (globals.sky_cube == 0u) { return globals.sky_radiance.rgb; }
    const float lod = saturate(roughness) * float(TAU_SKY_SPECULAR_MIPS - 1u);
    return getTextureCube(globals.sky_specular).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), sky_dir(d), lod).rgb *
           globals.sky_radiance.rgb;
}
