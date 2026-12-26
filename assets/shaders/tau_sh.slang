// 2-band (L0 + L1) spherical harmonics' irradiance
module tau_sh;

public static const float SH_Y0 = 0.282094792f; // 1 / (2 sqrt(pi))
public static const float SH_Y1 = 0.488602512f; // sqrt(3) / (2 sqrt(pi))

// one channel's radiance SH (L0, L1 xyz) as E(n) / pi (what albedo multiplies)
public float sh_irradiance_over_pi(float4 c, float3 n)
{ return max(0.0f, SH_Y0 * c.x + (2.0f / 3.0f) * SH_Y1 * dot(c.yzw, n)); }

// the radiance SH per channel of E / pi towards +x, +y, +z (e_pos) and -x, -y, -z (e_neg), x scale: E(+a) + E(-a) gives
// L0, E(+a) - E(-a) the L1 component
public void sh_from_axes(float3 e_pos[3], float3 e_neg[3], float scale, out float4 sh[3])
{
    [ForceUnroll]
    for (uint ch = 0; ch < 3; ++ch)
    {
        const float3 ep = float3(e_pos[0][ch], e_pos[1][ch], e_pos[2][ch]) * scale;
        const float3 en = float3(e_neg[0][ch], e_neg[1][ch], e_neg[2][ch]) * scale;
        sh[ch] = float4(dot(ep + en, 1.0f) / (6.0f * SH_Y0), 0.75f * (ep - en) / SH_Y1);
    }
}
