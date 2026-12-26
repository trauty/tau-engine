// the light at a ray hit: the engine's hit models (Lambert; a reflection / capture hit at the screen's shadow filters,
// a radiance cache cell at coarse visibility) and HitLight, the ILightContext a shaded class sees there
module tau_hit_light;

import tau_brdf;
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_lights;
import tau_material;
import tau_probes;
import tau_shadow;
import tau_sky;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// the lookup's offset clipped by a short ray: it never crosses the floor under the hit (m, 0.5 x the free distance)
float probe_bias_max(float3 pos, float3 ng, float3 n, float3 dir)
{
    float t;
    const float3 towards = normalize(n * TAU_GI_PROBE_NORMAL_BIAS - dir * TAU_GI_PROBE_VIEW_BIAS);
    trace_occluder(offset_ray_origin(pos, ng), towards, TAU_REFL_BIAS_RAY, TAU_RAY_MASK_OPAQUE, t);
    return 0.5f * t;
}

// a reflection / capture hit, added to `radiance`: the directional light and the local lights (VIS_FILTER the cascades
// and the screen's filters, VIS_RAYS rays: a probe capture doesn't change with the view), the probes' irradiance x the
// albedo. Metals take their albedo x it too, a stand-in for their own specular (no reflections of reflections). n:
// Lambert's normal; dir: the ray's; raw
public float3 reflection_hit_model<let VIS : int>(float3 radiance, float3 pos, float3 ng, float3 n, float3 dir,
                                                  MaterialSample m, LightRefs lights, uint shadow_max)
{
    const float3 albedo = m.albedo * (1.0f - m.metallic);
    if (VIS != VIS_RAYS)
    {
        radiance += eval_dir_light_in<true>(dir_light_maps(), pos, ng, n, -dir, albedo, -1.0f, 0.0f, no_drawn_lod());
    }
    else
    {
        const float3 dir_light = eval_dir_light_unshadowed(ng, n, -dir, albedo, -1.0f, 0.0f);
        const bool shadows = (globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) != 0u;
        if (any(dir_light > 0.0f) &&
            (!shadows ||
             trace_visible(offset_ray_origin(pos, ng), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW)))
        {
            radiance += dir_light * fog_dir_light_transmittance_dense(pos);
        }
    }
    radiance += eval_local_lights_lambert<1, VIS>(lights, pos, ng, n, albedo, shadow_max);

    float3 irradiance;
    if (globals.gi != 0)
    {
        GiData* gi = gi_data();
        const float bias_max = probe_bias_max(pos, ng, n, dir);
        irradiance = sample_irradiance_clipped(gi, pos, n, -dir, bias_max) / gi_world_exposure(gi);
    }
    else
    {
        irradiance = sky_irradiance_over_pi(n) * globals.ambient_scale;
    }
    return radiance + m.albedo * irradiance;
}

// the albedo of a surface the light only passes on its way to the visible ones, its specular's share spread as diffuse:
// for light from everywhere, and for light at an angle of cosine nl
public float3 gi_albedo(MaterialSample m) { return sent_albedo(m.albedo, m.roughness, m.metallic); }

float3 gi_albedo_at(MaterialSample m, float nl) { return sent_albedo_at(nl, m.albedo, m.roughness, m.metallic); }

// a reflection / capture hit's direct light, added to `radiance`: the directional light and the local lights
// (VIS_FILTER the cascades and the screen's filters, VIS_RAYS rays: a probe capture doesn't change with the view).
// n: Lambert's normal; dir: the ray's; albedo: what is left to add, x hit_ambient; raw
public float3 reflection_hit_model<let VIS : int>(float3 radiance, float3 pos, float3 ng, float3 n, float3 dir,
                                                  MaterialSample m, LightRefs lights, uint shadow_max,
                                                  out float3 albedo)
{
    // what the mirror (hit_mirror) leaves
    albedo = ambient_diffuse_weight(m.albedo, surface_brdf(n, -dir, m.albedo, m.roughness, m.metallic));
    if (VIS != VIS_RAYS)
    {
        radiance += eval_dir_light_in<true>(dir_light_maps(), pos, ng, n, -dir, lambert_brdf(albedo), no_drawn_lod());
    }
    else
    {
        const float3 dir_light = eval_dir_light_unshadowed(ng, n, -dir, lambert_brdf(albedo));
        const bool shadows = (globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) != 0u;
        if (any(dir_light > 0.0f) &&
            (!shadows ||
             trace_visible(offset_ray_origin(pos, ng), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW)))
        {
            radiance += dir_light * fog_dir_light_transmittance_dense(pos);
        }
    }
    return radiance + eval_local_lights_lambert<1, VIS>(lights, pos, ng, n, albedo, shadow_max);
}

// a radiance cache cell's bounce towards d, E / pi x the world exposure: `traced`, its rays' (gi.bounce_rays > 0: one
// value for every d, a cell is seen head-on), else the probes' irradiance at it (last frame's). dir: the ray's that hit
// the cell
float3 cache_bounce(GiData* gi, float3 traced, float3 pos, float3 n, float3 d, float3 dir)
{ return gi.bounce_rays > 0u ? traced : sample_irradiance_bounce_towards(gi, pos, n, d, -dir); }

// a radiance cache cell from `radiance` (raw): the directional light and the local lights at coarse visibility, x the
// GI's world exposure, + its bounce (cache_bounce, last frame's light: multi-bounce) x the albedo. albedo: the diffuse
// one; dir: the ray's; traced: the cell's traced bounce (gi.bounce_rays > 0)
public float3 cache_hit_model(GiData* gi, float3 radiance, float3 pos, float3 ng, float3 n, float3 dir, float3 albedo,
                              float3 traced)
{
    radiance += eval_dir_light_coarse(dir_light_maps(), pos, ng, n, albedo);
    radiance += eval_local_lights_lambert<1, VIS_COARSE>(gi.lights, pos, ng, n, albedo, gi.shadowed_lights);
    radiance *= gi_world_exposure(gi);
    if ((gi.flags & TAU_GI_BOUNCE) != 0u) { radiance += albedo * cache_bounce(gi, traced, pos, n, n, dir); }
    return radiance;
}

// a radiance cache cell from `radiance` (raw): the directional light and the local lights at coarse visibility, x the
// GI's world exposure, + its bounce (cache_bounce, last frame's light: multi-bounce), each x gi_albedo. dir: the ray's;
// traced: the cell's traced bounce (gi.bounce_rays > 0)
public float3 cache_hit_model(GiData* gi, float3 radiance, float3 pos, float3 ng, float3 n, float3 dir,
                              MaterialSample m, float3 traced)
{
    radiance += eval_dir_light_coarse(dir_light_maps(), pos, ng, n,
                                      gi_albedo_at(m, dot(n, globals.dir_light_direction.xyz)));
    // one albedo for all of them, at a middling angle: at grazing ones little light arrives
    radiance += eval_local_lights_lambert<1, VIS_COARSE>(gi.lights, pos, ng, n, gi_albedo_at(m, 0.7f),
                                                         gi.shadowed_lights);
    radiance *= gi_world_exposure(gi);
    if ((gi.flags & TAU_GI_BOUNCE) != 0u)
    {
        // the probes' irradiance runs bright near walls: the diffuse albedo alone keeps the bounces from adding it up
        const float3 albedo = gi.bounce_rays > 0u ? gi_albedo(m) : m.albedo * (1.0f - m.metallic);
        radiance += albedo * cache_bounce(gi, traced, pos, n, n, dir);
    }
    return radiance;
}

// a shaded class at a ray hit: the hit model's lights, shadows and ambient. VIS_COARSE: a radiance cache cell (coarse
// visibility, the bounce's irradiance), else a reflection (VIS_FILTER) / capture (VIS_RAYS) hit
public struct HitLight<let VIS : int> : ILightContext
{
    public float3 pos;
    public float3 ng;
    // the interpolated normal: the lookups', the ratio's Lambert weight
    public float3 n;
    // the ray's direction, towards the hit
    public float3 dir;
    // hit_free_space
    public float3 free;
    public LightRefs lights;
    // the shadowed point / spot lights tested, the rest at their ratio
    public uint shadow_max;
    public float view_exposure;
    // a cache cell's traced bounce (cache_bounce)
    public float3 bounce;

    // through the fog
    float dir_light_visibility_hit()
    {
        float vis;
        if (VIS == VIS_COARSE) { vis = dir_light_visibility_coarse(dir_light_maps(), pos, ng); }
        else if (VIS == VIS_FILTER) { vis = dir_light_visibility(dir_light_maps(), pos, ng, no_drawn_lod()); }
        else if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { vis = 1.0f; }
        else
        {
            vis = trace_visible(offset_ray_origin(pos, ng), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW)
                      ? 1.0f
                      : 0.0f;
        }
        return vis > 0.0f ? vis * fog_dir_light_transmittance_dense(pos) : 0.0f;
    }

    public void each_light<V : ILightVisitor>(inout V visitor)
    {
        LightSample s;
        if (dir_light_sample(ng, s))
        {
            if (s.visibility > 0.0f && any(s.illuminance > 0.0f)) { s.visibility = dir_light_visibility_hit(); }
            visitor.light(s);
        }
        const HitRays rays = { pos, ng };
        visit_local_lights<1, VIS, 2, UNTESTED_BUDGET>(lights, no_light_tiles(), pos, ng, n, rays, shadow_max, visitor);
    }

    // the probes' irradiance towards d (a cell: its bounce, 0 without it); GI off the sky x ambient_scale
    public float3 diffuse_ambient(float3 d)
    {
        if (globals.gi == 0) { return sky_irradiance_over_pi(d) * globals.ambient_scale; }
        GiData* gi = gi_data();
        if (VIS == VIS_COARSE)
        {
            if ((gi.flags & TAU_GI_BOUNCE) == 0u) { return 0.0f; }
            return cache_bounce(gi, bounce, pos, n, d, dir) / gi_world_exposure(gi);
        }
        return sample_irradiance_towards_clipped(gi, pos, n, d, -dir, probe_bias_max(pos, ng, n, dir)) /
               gi_world_exposure(gi);
    }

    // the probes' irradiance towards d, no reflection probes (a capture would read itself); GI off the sky's
    public float3 specular_ambient(float3 d, float roughness)
    {
        if (globals.gi == 0) { return sky_specular(d, roughness) * globals.ambient_scale; }
        return diffuse_ambient(d);
    }

    public float occlusion() { return 1.0f; }

    public float3 standard(MaterialSample m)
    {
        if (VIS == VIS_COARSE)
        {
            GiData* gi = gi_data();
            return cache_hit_model(gi, 0.0f, pos, ng, m.normal, dir, m.albedo * (1.0f - m.metallic), bounce) /
                   gi_world_exposure(gi);
        }
        return reflection_hit_model<VIS>(0.0f, pos, ng, m.normal, dir, m, lights, shadow_max);
    }

    public float exposure() { return view_exposure; }
}

// s: the hit's surface (hit_surface); exposure: what the result is viewed at (the view's, a capture's, the GI's
// world exposure for a cache cell)
public HitLight<VIS> hit_light<let VIS : int>(SurfaceInput s, float3 dir, LightRefs lights, uint shadow_max,
                                               float exposure)
{
    HitLight<VIS> h;
    h.pos = s.position;
    h.ng = s.geo_normal;
    h.n = s.normal;
    h.dir = dir;
    h.lights = lights;
    h.shadow_max = shadow_max;
    h.view_exposure = exposure;
    h.bounce = 0.0f;
    return h;
}

// s: the hit's surface (hit_surface); free: hit_free_space (a cache cell: none); exposure: what the result is viewed at
// (the view's, a capture's, the GI's world exposure for a cache cell)
public HitLight<VIS> hit_light<let VIS : int>(SurfaceInput s, float3 dir, float3 free, LightRefs lights,
                                               uint shadow_max, float exposure)
{
    HitLight<VIS> h;
    h.pos = s.position;
    h.ng = s.geo_normal;
    h.n = s.normal;
    h.dir = dir;
    h.free = free;
    h.lights = lights;
    h.shadow_max = shadow_max;
    h.view_exposure = exposure;
    h.bounce = 0.0f;
    return h;
}
