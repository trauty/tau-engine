// 2-band (L0 + L1) spherical harmonics of the screen GI's gather: a cosine-distributed sample's projection, the luma
// pair (L0 per channel, L1 of the luminance) and its irradiance
module tau_sh;

public static const float SH_Y0 = 0.282094792f; // 1 / (2 sqrt(pi))
public static const float SH_Y1 = 0.488602512f; // sqrt(3) / (2 sqrt(pi))
static const float3 SH_LUMA_W = float3(0.2126f, 0.7152f, 0.0722f);

// radiance l from dir, a cosine-distributed sample around the normal with weight w (1 / pdf): L0 from the radiance
// alone, so at the normal L0 and L1 give half the irradiance estimate each (the plain projection drops one-sided
// light's L2 band: bounce-lit walls 2-3 % dark); L1 keeps the response for other normals
public float4 sh_project_hemi(float3 dir, float l, float w) { return float4(0.5f * l / SH_Y0, SH_Y1 * dir * (l * w)); }

// a sample into the luma pair: a = (L0 r, g, b, the luminance's L1 x), b = (L1 y, z)
public void sh_luma_project(float3 dir, float3 radiance, float w, out float4 a, out float2 b)
{
    const float4 y = sh_project_hemi(dir, dot(radiance, SH_LUMA_W), w);
    a = float4(0.5f * radiance / SH_Y0, y.y);
    b = y.zw;
}

// one channel's radiance SH (L0, L1 xyz) as E(n) / pi (what albedo multiplies)
public float sh_irradiance_over_pi(float4 c, float3 n)
{ return max(0.0f, SH_Y0 * c.x + (2.0f / 3.0f) * SH_Y1 * dot(c.yzw, n)); }

// the luma pair's E(n) / pi (what albedo multiplies): each channel's L1 is the luminance's x its share of L0, one
// colour for the directional part
public float3 sh_luma_irradiance_over_pi(float4 a, float2 b, float3 n)
{
    const float y0 = dot(a.xyz, SH_LUMA_W);
    const float dir = (2.0f / 3.0f) * SH_Y1 * dot(float3(a.w, b), n);
    const float3 share = y0 > 1e-12f ? a.xyz / y0 : float3(0.0f);
    return max(SH_Y0 * a.xyz + dir * share, 0.0f);
}
