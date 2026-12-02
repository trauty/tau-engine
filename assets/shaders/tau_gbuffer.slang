// what the G-buffer stores and how its readers decode it
//   albedo   RGBA8_UNORM  sRGB-encoded base colour (compute cannot write sRGB images: readers decode); alpha
//                         albedo_alpha: a shaded class's pixel, a light-backed decal's glow
//   normal   RGBA16_SNORM xy octahedral shading normal, zw octahedral geometric normal (facing the viewer)
//   material RG8_UNORM    roughness (after specular AA), metallic
//   emissive B10G11R11    emitted radiance, nits x the view's exposure
//   motion   RG16F        uv offset to this pixel's position last frame, jitter-free
module tau_gbuffer;

static float2 sign_not_zero(float2 v) { return float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f); }

// unit vector <-> [-1, 1]^2
public float2 oct_encode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z >= 0.0f ? n.xy : (1.0f - abs(n.yx)) * sign_not_zero(n.xy);
}

public float3 oct_decode(float2 p)
{
    float3 n = float3(p, 1.0f - abs(p.x) - abs(p.y));
    const float t = saturate(-n.z);
    n.xy -= t * sign_not_zero(n.xy);
    return normalize(n);
}

public float3 linear_to_srgb(float3 c)
{
    c = saturate(c);
    return select(c <= 0.0031308f, c * 12.92f, 1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
}

public float3 srgb_to_linear(float3 c) { return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f)); }

// the albedo's alpha: 1 a plain pixel, 2/3 one whose emission is mostly a light-backed decal's glow (its light reaches
// the scene through the area light), 1/3 a shaded class's pixel with that glow, 0 a shaded class's
public float albedo_alpha(bool shaded, bool glow)
{ return (shaded ? 0.0f : 2.0f / 3.0f) + (shaded == glow ? 1.0f / 3.0f : 0.0f); }

public bool albedo_shaded(float a) { return a < 0.5f; }

public bool albedo_glow(float a) { return abs(a - 0.5f) < 1.0f / 3.0f; }

// specular AA: alpha^2 widened by the normal variance in the pixel footprint (Kaplanyan 2016, var_ss from the
// normal's change across the pixel) and the shortened filtered normal map (Toksvig, normal_len)
public float specular_aa_roughness(float roughness, float normal_len, float var_ss)
{
    const float var_tx = saturate((1.0f - normal_len) / max(normal_len, 1e-3f));
    const float a2 = roughness * roughness * roughness * roughness + min(2.0f * (var_ss + var_tx), 0.18f);
    return clamp(sqrt(sqrt(saturate(a2))), 0.02f, 1.0f);
}
