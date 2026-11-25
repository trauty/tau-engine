// light evaluation: BRDF, the sun and its visibility; raw radiance, the callers apply the exposure
module tau_lighting;

import tau_globals;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// Lambert + GGX (height-correlated Smith, Schlick Fresnel); BRDF x cos(theta_l)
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
    const float dd = nh * nh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / (PI * dd * dd);
    const float gv = nl * sqrt(nv * nv * (1.0f - a2) + a2);
    const float gl = nv * sqrt(nl * nl * (1.0f - a2) + a2);
    const float vis = 0.5f / max(gv + gl, 1e-5f);
    const float3 f0 = lerp(float3(0.04f), albedo, metallic);
    const float3 f = f0 + (1.0f - f0) * pow(1.0f - vh, 5.0f);

    const float3 diffuse = albedo * (1.0f - metallic) / PI;
    return (diffuse * (1.0f - f) + d * vis * f) * nl;
}

// Lambert only, view independent
public float3 eval_diffuse_cos(float3 n, float3 l, float3 albedo) { return albedo / PI * max(dot(n, l), 0.0f); }

// roughness < 0: Lambert only
public float3 eval_any_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{
    return roughness < 0.0f ? eval_diffuse_cos(n, l, albedo) : eval_brdf_cos(n, v, l, albedo, roughness, metallic);
}

// off the surface along the geometric normal, scaled with the position's magnitude
public float3 offset_ray_origin(float3 p, float3 ng)
{
    const float scale = 1e-4f * max(1.0f, max(abs(p.x), max(abs(p.y), abs(p.z))));
    return p + ng * (2e-3f + scale);
}

// one ray towards the sun
public float sun_visibility(float3 pos, float3 ng)
{
    if ((globals.sun_flags & TAU_SUN_SHADOWS) == 0u) { return 1.0f; }
    return trace_visible(offset_ray_origin(pos, ng), globals.sun_dir.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
}

// the shadowed sun; ng: the geometric normal (ray offset, terminator)
public float3 eval_sun(float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    if ((globals.sun_flags & TAU_SUN_VALID) == 0u) { return 0.0f; }
    const float3 l = globals.sun_dir.xyz;
    if (dot(ng, l) <= 0.0f) { return 0.0f; }
    const float3 brdf = eval_any_brdf_cos(n, v, l, albedo, roughness, metallic);
    if (all(brdf <= 0.0f)) { return 0.0f; }
    const float vis = sun_visibility(pos, ng);
    return vis > 0.0f ? brdf * globals.sun_illuminance.rgb * vis : 0.0f;
}
