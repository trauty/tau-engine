// the surface model: Lambert + GGX (height-correlated Smith, Schlick Fresnel, F0 0.04 for dielectrics), its split-sum
// environment term from the LTC table's amplitude (ltc_data.h, fitted to this GGX) and its importance sampling. A
// white surface sends back all the light it gets at any roughness and angle: the specular takes what its microfacets
// scatter more than once (Turquin 2019), the diffuse what the specular leaves. Exported to classes through tau_material
module tau_brdf;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// a dielectric's reflectance at normal incidence
public static const float DIELECTRIC_F0 = 0.04f;

public float3 specular_f0(float3 albedo, float metallic) { return lerp(float3(DIELECTRIC_F0), albedo, metallic); }

// c: the cosine between the view (or light) and the half vector
public float3 fresnel_schlick(float3 f0, float c)
{
    const float x = 1.0f - c;
    const float x2 = x * x;
    return f0 + (1.0f - f0) * (x2 * x2 * x);
}

// GGX's normal distribution; a2: roughness^4
public float ggx_d(float nh, float a2)
{
    const float dd = nh * nh * (a2 - 1.0f) + 1.0f;
    return a2 / (PI * dd * dd);
}

// height-correlated Smith: G2 / (4 n.v n.l) = 0.5 / (gv + gl)
void smith_terms(float nv, float nl, float a2, out float gv, out float gl)
{
    gv = nl * sqrt(nv * nv * (1.0f - a2) + a2);
    gl = nv * sqrt(nl * nl * (1.0f - a2) + a2);
}

public float smith_vis(float nv, float nl, float a2)
{
    float gv, gl;
    smith_terms(nv, nl, a2, gv, gl);
    return 0.5f / max(gv + gl, 1e-5f);
}

// BRDF x cos(theta_l)
public float3 eval_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{
    const float nl = dot(n, l);
    if (nl <= 0.0f) { return 0.0f; }
    const float nv = max(dot(n, v), 1e-4f);
    const float3 h = normalize(v + l);
    const float nh = saturate(dot(n, h));
    const float vh = saturate(dot(v, h));

    const float a = roughness * roughness;
    const float a2 = a * a;
    const float d = ggx_d(nh, a2);
    const float vis = smith_vis(nv, nl, a2);
    const float3 f0 = specular_f0(albedo, metallic);
    const float3 f = fresnel_schlick(f0, vh);

    const float3 diffuse = albedo * (1.0f - metallic) / PI;
    return (diffuse * (1.0f - f) + d * vis * f) * nl;
}

// the specular lobe D x Vis x cos without Fresnel; a: roughness^2
public float specular_lobe(float3 n, float3 v, float3 l, float a)
{
    const float nl = dot(n, l);
    if (nl <= 0.0f) { return 0.0f; }
    const float nv = max(dot(n, v), 1e-4f);
    const float nh = saturate(dot(n, normalize(v + l)));
    const float a2 = a * a;
    const float d = ggx_d(nh, a2);
    float gv, gl;
    smith_terms(nv, nl, a2, gv, gl);
    return d * 0.5f / max(gv + gl, 1e-5f) * nl;
}

// the LTC table's texel for a perceptual roughness and n.v; the amplitude half starts at u = 0.5
public float2 ltc_uv(float roughness, float nv)
{
    return (float2(saturate(roughness), sqrt(saturate(1.0 - nv))) * float(TAU_LTC_SIZE - 1) + 0.5) /
           float2(2.0 * TAU_LTC_SIZE, TAU_LTC_SIZE);
}

// the single-scattering specular's directional albedo with F = 1 and its Schlick part: F0 x + (1 - F0) y
public float2 ltc_amplitude(float roughness, float nv)
{
    return getTexture(globals.ltc_lut)
        .SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), ltc_uv(roughness, nv) + float2(0.5, 0.0), 0.0)
        .xy;
}

// the light the microfacets scatter more than once, x F0: what F = 1 loses to a single scattering, over what it keeps
public float multiscatter_gain(float2 amp) { return 1.0f / max(amp.x, 1e-3f) - 1.0f; }

// the specular's directional albedo, multiple scattering included
public float3 specular_albedo(float3 f0, float2 amp)
{ return (f0 * amp.x + (1.0f - f0) * amp.y) * (1.0f + f0 * multiscatter_gain(amp)); }

// the share of the light a dielectric's specular leaves its diffuse
public float diffuse_share(float2 amp) { return 1.0f - specular_albedo(DIELECTRIC_F0, amp).x; }

// a surface's response towards one view direction, read once and lit by every light
public struct SurfaceBrdf
{
    public float3 albedo;
    public float roughness; // < 0: Lambert only
    public float metallic;
    public float2 amp; // ltc_amplitude towards the viewer
    public float share; // diffuse_share
    public float gain; // multiscatter_gain
};

public SurfaceBrdf surface_brdf(float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    SurfaceBrdf b;
    b.albedo = albedo;
    b.roughness = roughness;
    b.metallic = metallic;
    b.amp = ltc_amplitude(roughness, saturate(dot(n, v)));
    b.share = diffuse_share(b.amp);
    b.gain = multiscatter_gain(b.amp);
    return b;
}

public SurfaceBrdf lambert_brdf(float3 albedo)
{
    SurfaceBrdf b;
    b.albedo = albedo;
    b.roughness = -1.0f;
    b.metallic = 0.0f;
    b.amp = float2(1.0f, 0.0f);
    b.share = 1.0f;
    b.gain = 0.0f;
    return b;
}

// BRDF x cos(theta_l)
public float3 eval_brdf_cos(float3 n, float3 v, float3 l, SurfaceBrdf b)
{
    const float nl = dot(n, l);
    if (nl <= 0.0f) { return 0.0f; }
    const float nv = max(dot(n, v), 1e-4f);
    const float3 h = normalize(v + l);
    const float nh = saturate(dot(n, h));
    const float vh = saturate(dot(v, h));

    const float a = b.roughness * b.roughness;
    const float a2 = a * a;
    const float d = ggx_d(nh, a2);
    const float vis = smith_vis(nv, nl, a2);
    const float3 f0 = specular_f0(b.albedo, b.metallic);
    const float3 f = fresnel_schlick(f0, vh) * (1.0f + f0 * b.gain);

    const float3 diffuse = b.albedo * ((1.0f - b.metallic) * b.share / PI);
    return (diffuse + d * vis * f) * nl;
}

// Lambert only, view independent
public float3 eval_diffuse_cos(float3 n, float3 l, float3 albedo) { return albedo / PI * max(dot(n, l), 0.0f); }

// the split sum's environment BRDF: the specular directional albedo, x the prefiltered light towards the lobe
public float3 env_brdf(SurfaceBrdf b) { return specular_albedo(specular_f0(b.albedo, b.metallic), b.amp); }

public float3 env_brdf(float3 n, float3 v, float3 albedo, float roughness, float metallic)
{ return env_brdf(surface_brdf(n, v, albedo, roughness, metallic)); }

// eval_brdf_cos's diffuse (1 - F) over the ambient: about 1 - F0; base: the diffuse albedo before it
public float3 ambient_diffuse_weight(float3 base, float3 albedo, float metallic)
{ return base * (1.0f - metallic) * (1.0f - specular_f0(albedo, metallic)); }
// the diffuse's albedo under the ambient; base: its colour (glass scatters less than its albedo)
public float3 ambient_diffuse_weight(float3 base, SurfaceBrdf b)
{ return base * ((1.0f - b.metallic) * b.share); }

// ltc_amplitude's cosine-weighted mean over the angles, for light from everywhere (fitted, 0.003 off at most)
float2 mean_amplitude(float roughness)
{
    const float r = saturate(roughness);
    return float2(1.0f + r * r * (0.2773f - r * (2.1239f - r * 1.2576f)),
                  0.0496f - r * (0.0189f + r * (0.1341f - r * 0.1087f)));
}

// the whole surface as one Lambert albedo: the share it sends on, over all directions, of the light falling on it (the
// diffuse's share and the multiple scattering go by the viewer's angle: their means). amp: of the light's angle
float3 sent_albedo(float3 albedo, float metallic, float2 mean, float2 amp)
{
    const float3 f0 = specular_f0(albedo, metallic);
    return albedo * ((1.0f - metallic) * diffuse_share(mean)) +
           (f0 * amp.x + (1.0f - f0) * amp.y) * (1.0f + f0 * multiscatter_gain(mean));
}

// for light from everywhere: never above 1
public float3 sent_albedo(float3 albedo, float roughness, float metallic)
{
    const float2 mean = mean_amplitude(roughness);
    return sent_albedo(albedo, metallic, mean, mean);
}

// for light at an angle of cosine nl
public float3 sent_albedo_at(float nl, float3 albedo, float roughness, float metallic)
{ return sent_albedo(albedo, metallic, mean_amplitude(roughness), ltc_amplitude(roughness, saturate(nl))); }

// the GGX lobe's dominant direction (Lagarde & de Rousiers 2014): towards the normal as the roughness grows
public float3 specular_dominant_dir(float3 n, float3 v, float roughness)
{
    const float a = roughness * roughness;
    return normalize(lerp(n, reflect(-v, n), (1.0f - a) * (sqrt(1.0f - a) + a)));
}

// the specular occlusion of an obscurance ao (1: open) (Lagarde & de Rousiers 2014)
public float specular_occlusion(float nv, float ao, float roughness)
{ return saturate(pow(nv + ao, exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao); }

// GGX visible normals (Heitz 2018) in the frame (t, b, n), a = roughness^2; the half vector
public float3 sample_ggx_vndf(float3 v_l, float a, float2 u)
{
    const float3 vh = normalize(float3(a * v_l.x, a * v_l.y, v_l.z));
    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = lensq > 0.0f ? float3(-vh.y, vh.x, 0.0f) * rsqrt(lensq) : float3(1.0f, 0.0f, 0.0f);
    const float3 t2 = cross(vh, t1);
    const float r = sqrt(u.x);
    const float phi = 2.0f * PI * u.y;
    const float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    const float sv = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - sv) * sqrt(max(0.0f, 1.0f - p1 * p1)) + sv * p2;
    const float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0f, 1.0f - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(a * nh.x, a * nh.y, max(0.0f, nh.z)));
}

// pdf of l = reflect(-v, h) under sample_ggx_vndf: D(h) G1(v) / (4 n.v)
public float pdf_ggx_vndf(float3 n, float3 v, float3 l, float a)
{
    const float3 h = normalize(v + l);
    const float nh = saturate(dot(n, h));
    const float nv = max(dot(n, v), 1e-4f);
    const float a2 = a * a;
    const float d = ggx_d(nh, a2);
    const float g1 = 2.0f * nv / (nv + sqrt(a2 + (1.0f - a2) * nv * nv));
    return d * g1 / (4.0f * nv);
}
