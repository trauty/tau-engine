// display encoding and tonemappers: linear sRGB in, display-referred linear sRGB in [0, 1] out
module tau_color;

public float3 linear_to_srgb(float3 c)
{
    c = saturate(c);
    const float3 lo = c * 12.92f;
    const float3 hi = 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
    return float3(c.x <= 0.0031308f ? lo.x : hi.x, c.y <= 0.0031308f ? lo.y : hi.y, c.z <= 0.0031308f ? lo.z : hi.z);
}

public float3 srgb_to_linear(float3 c)
{
    const float3 lo = c / 12.92f;
    const float3 hi = pow((c + 0.055f) / 1.055f, 2.4f);
    return float3(c.x <= 0.04045f ? lo.x : hi.x, c.y <= 0.04045f ? lo.y : hi.y, c.z <= 0.04045f ? lo.z : hi.z);
}

public float luma_709(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// Narkowicz 2015, per channel
public float3 tonemap_aces(float3 x) { return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f)); }

public float3 tonemap_reinhard(float3 x) { return x / (1.0f + x); }

// Blender's AgX (Rec.2020 primaries) as Filament fits it: log2 encode over [-10, 6.5] stops around 0.18, the default
// contrast sigmoid as a polynomial (Iolite's minimal AgX)
static const float3x3 SRGB_TO_REC2020 =
    float3x3(0.6274f, 0.3293f, 0.0433f, 0.0691f, 0.9195f, 0.0113f, 0.0164f, 0.0880f, 0.8956f);
static const float3x3 REC2020_TO_SRGB =
    float3x3(1.6605f, -0.5876f, -0.0728f, -0.1246f, 1.1329f, -0.0083f, -0.0182f, -0.1006f, 1.1187f);
static const float3x3 AGX_INSET =
    float3x3(0.856627153315983f, 0.0951212405381588f, 0.0482516061458583f, 0.137318972929847f, 0.761241990602591f,
             0.101439036467562f, 0.11189821299995f, 0.0767994186031903f, 0.811302368396859f);
static const float3x3 AGX_OUTSET = float3x3(1.1271005818144368f, -0.11060664309660323f, -0.016493938717834573f,
                                            -0.1413297634984383f, 1.157823702216272f, -0.016493938717834257f,
                                            -0.14132976349843826f, -0.11060664309660294f, 1.2519364065950405f);
static const float AGX_MIN_EV = -12.47393f;
static const float AGX_MAX_EV = 4.026069f;

float3 agx_contrast(float3 x)
{
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

public float3 tonemap_agx(float3 c)
{
    c = mul(AGX_INSET, mul(SRGB_TO_REC2020, c));
    c = saturate((log2(max(c, 1e-10f)) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV));
    c = mul(AGX_OUTSET, agx_contrast(c));
    return saturate(mul(REC2020_TO_SRGB, pow(max(c, 0.0f), 2.2f)));
}

// Khronos PBR Neutral: linear below 0.76, the peak compressed towards 1 and desaturated beyond
public float3 tonemap_pbr_neutral(float3 c)
{
    const float START = 0.8f - 0.04f;
    const float DESATURATION = 0.15f;
    const float x = min(c.r, min(c.g, c.b));
    c -= x < 0.08f ? x - 6.25f * x * x : 0.04f;
    const float peak = max(c.r, max(c.g, c.b));
    if (peak < START) { return c; }
    const float d = 1.0f - START;
    const float new_peak = 1.0f - d * d / (peak + d - START);
    c *= new_peak / peak;
    const float g = 1.0f - 1.0f / (DESATURATION * (peak - new_peak) + 1.0f);
    return lerp(c, float3(new_peak), g);
}
