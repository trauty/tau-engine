// 2-band (L0 + L1) spherical harmonics' irradiance
module tau_sh;

public static const float SH_Y0 = 0.282094792f; // 1 / (2 sqrt(pi))
public static const float SH_Y1 = 0.488602512f; // sqrt(3) / (2 sqrt(pi))

// one channel's radiance SH (L0, L1 xyz) as E(n) / pi (what albedo multiplies)
public float sh_irradiance_over_pi(float4 c, float3 n)
{ return max(0.0f, SH_Y0 * c.x + (2.0f / 3.0f) * SH_Y1 * dot(c.yzw, n)); }
