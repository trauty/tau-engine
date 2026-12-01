// light evaluation: BRDF, the sun, the local lights and their visibility; raw radiance, the callers apply the exposure
module tau_lighting;

import tau_globals;
import tau_ltc;
import tau_shadow;
import tau_trace;
import tau_world_grid;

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

// the GGX lobe's dominant direction (Lagarde & de Rousiers 2014): towards the normal as the roughness grows
public float3 specular_dominant_dir(float3 n, float3 v, float roughness)
{
    const float a = roughness * roughness;
    return normalize(lerp(n, reflect(-v, n), (1.0f - a) * (sqrt(1.0f - a) + a)));
}

// the split sum's environment BRDF (Karis 2014, the analytic mobile fit): x the prefiltered light towards the lobe
public float3 env_brdf(float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    const float4 r = roughness * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28f * saturate(dot(n, v)))) * r.x + r.y;
    const float2 ab = float2(-1.04f, 1.04f) * a004 + r.zw;
    const float3 f0 = lerp(float3(0.04f), albedo, metallic);
    return f0 * ab.x + ab.y;
}

// roughness < 0: Lambert only
public float3 eval_any_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{ return roughness < 0.0f ? eval_diffuse_cos(n, l, albedo) : eval_brdf_cos(n, v, l, albedo, roughness, metallic); }

// off the surface along the geometric normal, scaled with the position's magnitude
public float3 offset_ray_origin(float3 p, float3 ng)
{
    const float scale = 1e-4f * max(1.0f, max(abs(p.x), max(abs(p.y), abs(p.z))));
    return p + ng * (2e-3f + scale);
}

// the cascades' filter, else (or outside them) one ray towards the sun
public float sun_visibility(float3 pos, float3 ng)
{
    if ((globals.sun_flags & TAU_SUN_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.sun_flags & TAU_SUN_MAPS) != 0u)
    {
        float vis;
        if (sun_shadow_pcf(pos, ng, 0.0f, vis)) { return vis; }
    }
    return trace_visible(offset_ray_origin(pos, ng), globals.sun_dir.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
}

// the sun without its shadow, 0 below the geometric surface; ng: the geometric normal (terminator)
public float3 eval_sun_unshadowed(float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    if ((globals.sun_flags & TAU_SUN_VALID) == 0u) { return 0.0f; }
    const float3 l = globals.sun_dir.xyz;
    if (dot(ng, l) <= 0.0f) { return 0.0f; }
    return eval_any_brdf_cos(n, v, l, albedo, roughness, metallic) * globals.sun_illuminance.rgb;
}

// the shadowed sun; ng: the geometric normal (ray offset, terminator)
public float3 eval_sun(float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    const float3 sun = eval_sun_unshadowed(ng, n, v, albedo, roughness, metallic);
    if (all(sun <= 0.0f)) { return 0.0f; }
    const float vis = sun_visibility(pos, ng);
    return vis > 0.0f ? sun * vis : 0.0f;
}

uint light_grid_cell(LightRefs r, float3 pos)
{ return world_grid_cell(pos, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS); }

// the lights the grid lists at pos (debug view)
public uint light_grid_listed(LightRefs r, float3 pos)
{ return r.count == 0u ? 0u : world_grid_count((uint*)r.grid, light_grid_cell(r, pos)); }

// unshadowed radiance arriving from one point/spot light, l and dist returned for the shadow ray
public float3 local_light_incident(Light light, float3 pos, out float3 l, out float dist)
{
    float3 to = light.position - pos;
    float d2 = dot(to, to);
    dist = sqrt(d2);
    l = to / max(dist, 1e-4);
    if (dist >= light.range) { return 0.0; }
    float r4 = (d2 * d2) / (light.range * light.range * light.range * light.range);
    float window = saturate(1.0 - r4);
    float atten = window * window / max(d2, 0.01);
    if ((light.flags & TAU_LIGHT_SPOT) != 0)
    {
        float s = saturate(dot(-l, light.direction) * light.spot_scale + light.spot_offset);
        atten *= s * s;
    }
    return light.color * atten;
}

// one point/spot light's unshadowed BRDF x cos x incident radiance, 0 below the geometric surface
float3 point_light_shade(Light light, float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness,
                         float metallic, out float3 l, out float dist)
{
    float3 li = local_light_incident(light, pos, l, dist);
    if (all(li <= 0.0) || dot(ng, l) <= 0.0) { return 0.0; }
    return eval_any_brdf_cos(n, v, l, albedo, roughness, metallic) * li;
}

// the light's atlas faces where it has them, else one ray to its centre; origin: offset_ray_origin
float local_light_visibility(Light light, float3 pos, float3 ng, float3 origin, float3 l, float dist)
{
    float vis;
    // fixed taps until TAA integrates rotated ones
    if (local_shadow_map(light, pos, ng, 0.0f, vis)) { return vis; }
    return trace_visible(origin, l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
}

// every local light the grid lists at pos, each tested (its atlas faces, else a ray), NO_SHADOW ones as they are.
// shadow_fade < 1 (a light gaining or losing its faces; 0 without them in the atlas's mode) leaves that share untested:
// it is scaled by the tested point/spot lights' contribution-weighted visibility. AREA = 0 compiles the area lights
// out (no slot holds one)
public float3 eval_local_lights<let AREA : int>(LightRefs r, float3 pos, float3 ng, float3 n, float3 v, float3 albedo,
                                                float roughness, float metallic)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    // the cell lists its area lights last
    const uint listed = brute ? r.count : world_grid_count(grid, cell);
    const uint count = brute ? listed : listed - min(world_grid_extra(grid, cell), listed);
    const float3 origin = offset_ray_origin(pos, ng);

    float3 sum = 0.0, rest = 0.0;
    float vis_lum = 0.0, all_lum = 0.0;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        Light light = lights[id];
        if (brute && light_is_area(light)) { continue; }
        // no sphere overlapping a surface
        light.radius = min(light.radius, 0.9f * ((float*)r.clearance)[id]);
        float3 l;
        float dist;
        float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0)
        {
            sum += c;
            continue;
        }
        float fd = light.shadow_fade;
        float lum = dot(c, float3(0.2126, 0.7152, 0.0722)) * fd;
        float vis = fd > 0.0 ? local_light_visibility(light, pos, ng, origin, l, dist) : 1.0;
        rest += c * (1.0 - fd);
        all_lum += lum;
        vis_lum += lum * vis;
        sum += c * (vis * fd);
    }
    const float ratio = all_lum > 0.0 ? vis_lum / all_lum : 1.0;
    sum += rest * ratio;
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        sum += eval_area_lights(r, cell, brute, brute ? 0u : count, listed, pos, ng, n, v, albedo, roughness, metallic,
                                origin, ratio);
    }
    return sum;
}

// the cell's area lights (k in [k0, k1); brute force: every slot, the others skipped), each tested like a point light
// at its centre; ratio: the point/spot lights' visibility for an untested share
float3 eval_area_lights(LightRefs r, uint cell, bool brute, uint k0, uint k1, float3 pos, float3 ng, float3 n, float3 v,
                        float3 albedo, float roughness, float metallic, float3 origin, float ratio)
{
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    uint* grid = (uint*)r.grid;
    float3 sum = 0.0;
    for (uint k = k0; k < k1; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (brute && !light_is_area(light)) { continue; }
        const float3 c = area_light_shade(light, shapes[id], pos, ng, n, v, albedo, roughness, metallic);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            sum += c;
            continue;
        }
        const float3 to = light.position - pos;
        const float dist = length(to);
        // < 1: fading in / out, the rest as untested
        const float fd = light.shadow_fade;
        const float vis = fd > 0.0 ? local_light_visibility(light, pos, ng, origin, to / max(dist, 1e-4), dist) : 1.0;
        sum += c * (vis * fd + (1.0 - fd) * ratio);
    }
    return sum;
}
