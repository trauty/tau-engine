// the light at a ray hit: the engine's hit models (Lambert; a reflection / capture hit at the screen's shadow filters,
// a radiance cache cell at coarse visibility) and HitLight, the ILightContext a shaded class sees there
module tau_hit_light;

import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_material;
import tau_probes;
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

// a reflection / capture hit, added to `radiance`: the directional light (the cascades, or a ray: a probe capture
// doesn't change with the view), the local lights through the screen's filters, the probes' irradiance x the albedo.
// Metals take their albedo x it too, a stand-in for their own specular (no reflections of reflections). n: Lambert's
// normal; dir: the ray's; raw
public float3 reflection_hit_model(float3 radiance, float3 pos, float3 ng, float3 n, float3 dir, MaterialSample m,
                                   LightRefs lights, uint shadow_max, bool dir_light_ray)
{
    const float3 albedo = m.albedo * (1.0f - m.metallic);
    if (!dir_light_ray)
    {
        radiance += eval_dir_light_in<true>(pos, ng, n, -dir, albedo, -1.0f, 0.0f, no_drawn_lod());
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
    radiance += eval_local_lights_lambert<1, 0>(lights, pos, ng, n, albedo, shadow_max);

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

// a radiance cache cell from `radiance` (raw): the directional light and the local lights at coarse visibility, x the
// GI's world exposure, + the probes' irradiance (last frame's: multi-bounce) x the albedo. albedo: the diffuse one;
// dir: the ray's
public float3 cache_hit_model(GiData* gi, float3 radiance, float3 pos, float3 ng, float3 n, float3 dir, float3 albedo)
{
    radiance += eval_dir_light_coarse(pos, ng, n, albedo);
    radiance += eval_local_lights_lambert<1, 1>(gi.lights, pos, ng, n, albedo, gi.shadowed_lights);
    radiance *= gi_world_exposure(gi);
    if ((gi.flags & TAU_GI_BOUNCE) != 0u) { radiance += albedo * sample_irradiance_bounce(gi, pos, n, -dir); }
    return radiance;
}

// a shaded class at a ray hit: the hit model's lights, shadows and ambient. COARSE: a radiance cache cell (coarse
// visibility, the bounce's irradiance), else a reflection / capture hit
public struct HitLight<let COARSE : int> : ILightContext
{
    public float3 pos;
    public float3 ng;
    // the interpolated normal: the lookups', the ratio's Lambert weight
    public float3 n;
    // the ray's direction, towards the hit
    public float3 dir;
    public LightRefs lights;
    // the shadowed point / spot lights tested, the rest at their ratio
    public uint shadow_max;
    // the directional light's shadow from a ray (a probe capture), else the cascades
    public bool dir_light_ray;
    public float view_exposure;

    // through the fog
    float dir_light_visibility_hit()
    {
        float vis;
        if (COARSE != 0) { vis = dir_light_visibility_coarse(pos, ng); }
        else if (!dir_light_ray) { vis = dir_light_visibility(pos, ng, no_drawn_lod()); }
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
        visit_local_lights<1, COARSE, 2, UNTESTED_BUDGET>(lights, pos, ng, n, no_drawn_lod(), shadow_max, visitor);
    }

    // the probes' irradiance towards d (a cell: the bounce's, 0 without it); GI off the sky x ambient_scale
    public float3 diffuse_ambient(float3 d)
    {
        if (globals.gi == 0) { return sky_irradiance_over_pi(d) * globals.ambient_scale; }
        GiData* gi = gi_data();
        if (COARSE != 0)
        {
            if ((gi.flags & TAU_GI_BOUNCE) == 0u) { return 0.0f; }
            return sample_irradiance_bounce_towards(gi, pos, n, d, -dir) / gi_world_exposure(gi);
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
        if (COARSE != 0)
        {
            GiData* gi = gi_data();
            return cache_hit_model(gi, 0.0f, pos, ng, m.normal, dir, m.albedo * (1.0f - m.metallic)) /
                   gi_world_exposure(gi);
        }
        return reflection_hit_model(0.0f, pos, ng, m.normal, dir, m, lights, shadow_max, dir_light_ray);
    }

    public float exposure() { return view_exposure; }
}

// s: the hit's surface (hit_surface); exposure: what the result is viewed at (the view's, a capture's, the GI's
// world exposure for a cache cell)
public HitLight<COARSE> hit_light<let COARSE : int>(SurfaceInput s, float3 dir, LightRefs lights, uint shadow_max,
                                                     bool dir_light_ray, float exposure)
{
    HitLight<COARSE> h;
    h.pos = s.position;
    h.ng = s.geo_normal;
    h.n = s.normal;
    h.dir = dir;
    h.lights = lights;
    h.shadow_max = shadow_max;
    h.dir_light_ray = dir_light_ray;
    h.view_exposure = exposure;
    return h;
}
