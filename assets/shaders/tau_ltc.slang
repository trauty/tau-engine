// area lights: one-sided rectangles and tubes, shaded with linearly transformed cosines (Heitz, Dupuy, Hill, Neubelt
// 2016) through the table in globals.ltc_lut (ltc_data.h, fitted to tau_brdf.slang's GGX). A tube is shaded as the
// rectangle through its axis that faces the shading point (2 r wide, its end caps folded into the length at equal
// area): exact for the cylinder's silhouette seen from the side. Both have uniform radiance color/area, so `color` is
// the intensity seen face-on, as a point light's
module tau_ltc;

import tau_brdf;
import tau_globals;
import tau_lights;

#include "tau/rhi/shader_shared.h"

// the light's emitting quad as seen from pos: its half-edge vectors a, b (corners centre +- a +- b), the normal of its
// side facing pos and its area; false when pos is behind a rectangle
public bool area_light_quad(Light light, LightShape shape, float3 pos, out float3 a, out float3 b, out float3 nq,
                            out float area)
{
    area = light_area(light);
    if ((light.flags & TAU_LIGHT_RECT) != 0u)
    {
        a = shape.axis;
        b = normalize(cross(light.direction, shape.axis)) * shape.half_height;
        nq = light.direction;
        return dot(pos - light.position, light.direction) > 0.0;
    }
    // the tube's axis
    const float3 ah = light.direction;
    const float3 w = pos - light.position;
    const float3 pp = w - ah * dot(w, ah);
    const float lp = length(pp);
    float3 t, bt;
    make_basis(ah, t, bt);
    nq = lp > 1e-6 ? pp / lp : t;
    const float r = shape.half_height;
    // caps at equal area: 2r x 2hl + pi r^2 = 2r x 2(hl + pi r / 4)
    a = ah * (length(shape.axis) + 0.7853982 * r);
    b = cross(ah, nq) * r;
    return true;
}

// a point uniform on the light's quad (the path tracer, exact in expectation): radiance x window x cos at the light /
// d^2 x area, the incident radiance over the sample's solid angle pdf; x the BRDF x cos and the visibility along
// (dir, dist)
public float3 area_light_sample(Light light, LightShape shape, float3 pos, float2 u, out float3 dir, out float dist)
{
    dir = 0.0f;
    dist = 0.0f;
    const float3 to = light.position - pos;
    const float dc = dot(to, to);
    if (dc >= light.range * light.range) { return 0.0f; }
    float3 a, b, nq;
    float area;
    if (!area_light_quad(light, shape, pos, a, b, nq, area)) { return 0.0f; }
    const float3 y = to + a * (2.0f * u.x - 1.0f) + b * (2.0f * u.y - 1.0f);
    const float d2 = max(dot(y, y), 1e-8f);
    dist = sqrt(d2);
    dir = y / dist;
    return light.color * (range_window(dc, light.range) * abs(dot(nq, dir)) / d2);
}

// z of the clamped cosine's edge integral between unit directions v1, v2: cross(v1, v2).z x theta / sin(theta) / 2 pi,
// the 1 / 2 pi folded into Hill and Heitz 2017's rational fit (accurate where acos is not)
float ltc_edge(float3 v1, float3 v2)
{
    const float x = dot(v1, v2);
    const float y = abs(x);
    const float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    const float b = 3.4175940 + (4.1616724 + y) * y;
    const float v = a / b;
    const float ts = x > 0.0 ? v : 0.5 * rsqrt(max(1.0 - x * x, 1e-7)) - v;
    return (v1.x * v2.y - v1.y * v2.x) * ts;
}

// integral of the normalised clamped cosine (z up) over the quad (l0, l1, l2, l3) clipped to z >= 0 (Heitz et al.
// 2016, ClipQuadToHorizon); either winding
public float ltc_quad(float3 l0, float3 l1, float3 l2, float3 l3)
{
    float3 L[5];
    L[0] = l0;
    L[1] = l1;
    L[2] = l2;
    L[3] = l3;
    L[4] = l0;
    const uint config =
        (l0.z > 0.0 ? 1u : 0u) | (l1.z > 0.0 ? 2u : 0u) | (l2.z > 0.0 ? 4u : 0u) | (l3.z > 0.0 ? 8u : 0u);
    uint n = 0;
    switch (config)
    {
    case 1:  n = 3; L[1] = -L[1].z * L[0] + L[0].z * L[1]; L[2] = -L[3].z * L[0] + L[0].z * L[3]; break;
    case 2:  n = 3; L[0] = -L[0].z * L[1] + L[1].z * L[0]; L[2] = -L[2].z * L[1] + L[1].z * L[2]; break;
    case 3:  n = 4; L[2] = -L[2].z * L[1] + L[1].z * L[2]; L[3] = -L[3].z * L[0] + L[0].z * L[3]; break;
    case 4:  n = 3; L[0] = -L[3].z * L[2] + L[2].z * L[3]; L[1] = -L[1].z * L[2] + L[2].z * L[1]; break;
    case 6:  n = 4; L[0] = -L[0].z * L[1] + L[1].z * L[0]; L[3] = -L[3].z * L[2] + L[2].z * L[3]; break;
    case 7:  n = 5; L[4] = -L[3].z * L[0] + L[0].z * L[3]; L[3] = -L[3].z * L[2] + L[2].z * L[3]; break;
    case 8:  n = 3; L[0] = -L[0].z * L[3] + L[3].z * L[0]; L[1] = -L[2].z * L[3] + L[3].z * L[2]; L[2] = L[3]; break;
    case 9:  n = 4; L[1] = -L[1].z * L[0] + L[0].z * L[1]; L[2] = -L[2].z * L[3] + L[3].z * L[2]; break;
    case 11: n = 5; L[4] = L[3]; L[3] = -L[2].z * L[3] + L[3].z * L[2]; L[2] = -L[2].z * L[1] + L[1].z * L[2]; break;
    case 12: n = 4; L[1] = -L[1].z * L[2] + L[2].z * L[1]; L[0] = -L[0].z * L[3] + L[3].z * L[0]; break;
    case 13: n = 5; L[4] = L[3]; L[3] = L[2]; L[2] = -L[1].z * L[2] + L[2].z * L[1];
             L[1] = -L[1].z * L[0] + L[0].z * L[1]; break;
    case 14: n = 5; L[4] = -L[0].z * L[3] + L[3].z * L[0]; L[0] = -L[0].z * L[1] + L[1].z * L[0]; break;
    case 15: n = 4; break;
    // 0: below the horizon; 5, 10: impossible for a planar quad
    default: n = 0; break;
    }
    if (n == 0) { return 0.0; }
    if (n == 3) { L[3] = L[0]; }
    if (n == 4) { L[4] = L[0]; }
    for (uint i = 0; i < 5; ++i) { L[i] = normalize(L[i]); }
    float sum = ltc_edge(L[0], L[1]) + ltc_edge(L[1], L[2]) + ltc_edge(L[2], L[3]);
    if (n >= 4) { sum += ltc_edge(L[3], L[4]); }
    if (n == 5) { sum += ltc_edge(L[4], L[0]); }
    return abs(sum);
}

// BRDF x cos integrated over the light (roughness < 0: Lambert only), times its radiance and range
// window; ng: a light entirely below the geometric surface gives nothing
public float3 area_light_shade(Light light, LightShape shape, float3 pos, float3 ng, float3 n, float3 v, float3 albedo,
                               float roughness, float metallic)
{
    const float3 to = light.position - pos;
    const float d2 = dot(to, to);
    if (d2 >= light.range * light.range) { return 0.0; }
    float3 a, b, nq;
    float area;
    if (!area_light_quad(light, shape, pos, a, b, nq, area)) { return 0.0; }
    const float3 q0 = to - a - b, q1 = to + a - b, q2 = to + a + b, q3 = to - a + b;
    if (max(max(dot(ng, q0), dot(ng, q1)), max(dot(ng, q2), dot(ng, q3))) <= 0.0) { return 0.0; }
    const float3 radiance = light.color * (range_window(d2, light.range) / max(area, 1e-8));

    // the frame (t1, t2, n) with v in the t1-n plane, as the fit's
    const float nv = dot(n, v);
    float3 t1 = v - n * nv;
    const float lt = length(t1);
    float3 tb;
    if (lt > 1e-4) { t1 /= lt; }
    else
    {
        make_basis(n, t1, tb);
    }
    const float3 t2 = cross(n, t1);
    const float3 p0 = float3(dot(q0, t1), dot(q0, t2), dot(q0, n));
    const float3 p1 = float3(dot(q1, t1), dot(q1, t2), dot(q1, n));
    const float3 p2 = float3(dot(q2, t1), dot(q2, t2), dot(q2, n));
    const float3 p3 = float3(dot(q3, t1), dot(q3, t2), dot(q3, n));
    const float diff = ltc_quad(p0, p1, p2, p3);
    if (roughness < 0.0) { return albedo * diff * radiance; }

    const float2 uv = ltc_uv(roughness, nv);
    const Texture2D lut = getTexture(globals.ltc_lut);
    const SamplerState clamp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float4 m = lut.SampleLevel(clamp, uv, 0.0);
    const float2 amp = lut.SampleLevel(clamp, uv + float2(0.5, 0.0), 0.0).xy;
    const float3x3 minv = float3x3(m.x, 0.0, m.y, 0.0, 1.0, 0.0, m.z, 0.0, m.w);
    float spec = ltc_quad(mul(minv, p0), mul(minv, p1), mul(minv, p2), mul(minv, p3));

    const float3 f0 = specular_f0(albedo, metallic);
    // the diffuse term's (1 - F) at the half vector towards the centre, as a point light's
    const float3 l = to * rsqrt(max(d2, 1e-12));
    const float vh = saturate(dot(v, normalize(v + l)));
    const float3 f = fresnel_schlick(f0, vh);
    // an emissive decal's light: no highlight where traced reflections show its glow (a sharp rectangle in a glossy
    // floor); rougher surfaces keep it, the only highlight they get
    if ((light.flags & TAU_LIGHT_DIFFUSE_ONLY) != 0u && globals.refl_rough_max > 0.0)
    {
        spec *= 1.0 -
                saturate((globals.refl_rough_max - roughness) / max(globals.refl_fade * globals.refl_rough_max, 1e-4));
    }
    return radiance * (albedo * (1.0 - metallic) * (1.0 - f) * diff + specular_albedo(f0, amp) * spec);
}

// BRDF x cos integrated over the light (lambert_brdf: Lambert only), times its radiance and range
// window; ng: a light entirely below the geometric surface gives nothing
public float3 area_light_shade(Light light, LightShape shape, float3 pos, float3 ng, float3 n, float3 v,
                               SurfaceBrdf s)
{
    const float3 to = light.position - pos;
    const float d2 = dot(to, to);
    if (d2 >= light.range * light.range) { return 0.0; }
    float3 a, b, nq;
    float area;
    if (!area_light_quad(light, shape, pos, a, b, nq, area)) { return 0.0; }
    const float3 q0 = to - a - b, q1 = to + a - b, q2 = to + a + b, q3 = to - a + b;
    if (max(max(dot(ng, q0), dot(ng, q1)), max(dot(ng, q2), dot(ng, q3))) <= 0.0) { return 0.0; }
    const float3 radiance = light.color * (range_window(d2, light.range) / max(area, 1e-8));

    // the frame (t1, t2, n) with v in the t1-n plane, as the fit's
    const float nv = dot(n, v);
    float3 t1 = v - n * nv;
    const float lt = length(t1);
    float3 tb;
    if (lt > 1e-4) { t1 /= lt; }
    else
    {
        make_basis(n, t1, tb);
    }
    const float3 t2 = cross(n, t1);
    const float3 p0 = float3(dot(q0, t1), dot(q0, t2), dot(q0, n));
    const float3 p1 = float3(dot(q1, t1), dot(q1, t2), dot(q1, n));
    const float3 p2 = float3(dot(q2, t1), dot(q2, t2), dot(q2, n));
    const float3 p3 = float3(dot(q3, t1), dot(q3, t2), dot(q3, n));
    const float diff = ltc_quad(p0, p1, p2, p3);
    if (s.roughness < 0.0) { return s.albedo * diff * radiance; }

    const float4 m = getTexture(globals.ltc_lut)
                         .SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), ltc_uv(s.roughness, nv), 0.0);
    const float3x3 minv = float3x3(m.x, 0.0, m.y, 0.0, 1.0, 0.0, m.z, 0.0, m.w);
    float spec = ltc_quad(mul(minv, p0), mul(minv, p1), mul(minv, p2), mul(minv, p3));

    // an emissive decal's light: no highlight where traced reflections show its glow (a sharp rectangle in a glossy
    // floor); rougher surfaces keep it, the only highlight they get
    if ((light.flags & TAU_LIGHT_DIFFUSE_ONLY) != 0u && globals.refl_rough_max > 0.0)
    { spec *= 1.0 - traced_weight(s.roughness, s.metallic); }
    return radiance * (ambient_diffuse_weight(s.albedo, s) * diff + env_brdf(s) * spec);
}

// an area light as one direction (to its centre) for a shaded class: the illuminance a plane facing that direction gets
// from the whole quad (pi x its clamped cosine integral x the radiance), range window included; below: the quad lies
// entirely below the geometric surface; false: out of range or behind a rectangle
public bool area_light_facing(Light light, LightShape shape, float3 pos, float3 ng, out float3 l, out float dist,
                              out float3 illuminance, out bool below)
{
    l = 0.0;
    dist = 0.0;
    illuminance = 0.0;
    below = true;
    const float3 to = light.position - pos;
    const float d2 = dot(to, to);
    if (d2 >= light.range * light.range) { return false; }
    float3 a, b, nq;
    float area;
    if (!area_light_quad(light, shape, pos, a, b, nq, area)) { return false; }
    dist = sqrt(d2);
    l = to / max(dist, 1e-4);
    const float3 q0 = to - a - b, q1 = to + a - b, q2 = to + a + b, q3 = to - a + b;
    below = max(max(dot(ng, q0), dot(ng, q1)), max(dot(ng, q2), dot(ng, q3))) <= 0.0;
    float3 t1, t2;
    make_basis(l, t1, t2);
    const float ff =
        ltc_quad(float3(dot(q0, t1), dot(q0, t2), dot(q0, l)), float3(dot(q1, t1), dot(q1, t2), dot(q1, l)),
                 float3(dot(q2, t1), dot(q2, t2), dot(q2, l)), float3(dot(q3, t1), dot(q3, t2), dot(q3, l)));
    illuminance = light.color * (range_window(d2, light.range) / max(area, 1e-8) * PI * ff);
    return any(illuminance > 0.0);
}
