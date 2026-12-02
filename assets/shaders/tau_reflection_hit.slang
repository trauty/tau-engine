// a reflection ray's hit off screen, shaded (reflect.slang, refl_probe.slang): emission, the sun and the local lights
// through the screen's shadow filters (a ray only where no map holds the point), the probes' irradiance x the albedo.
// Metals take their albedo x it too, a stand-in for their own specular (no reflections of reflections). Lambert at
// the interpolated normal, the texture level from the ray's footprint; raw radiance
module tau_reflection_hit;

import tau_classes;
import tau_decals;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_probes;
import tau_sky;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// footprint: the ray's width at the hit (m); sun_ray: the sun's shadow from a ray, not the cascades that follow the
// camera (a probe capture doesn't change with the view)
public float3 shade_reflection_hit(TraceHit hit, float3 dir, float footprint, LightRefs lights, uint shadowed_lights,
                                   DecalRefs decals, bool sun_ray = false)
{
    const SurfaceInput s = hit_surface(hit, dir, false);
    const FixedLod lod = FixedLod(clamp(log2(max(footprint * 512.0f, 1.0f)), 0.0f, 10.0f));
    MaterialSample m = hit_material(hit.instance, s, lod);
    if (decals.count != 0u)
    {
        // a light-backed decal's glow shows as it is: a mirror sees the decal, not its light
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        apply_decals(decals, globals.camera_pos.xyz, s, float3(0.0f), float3(0.0f), decal_receive(inst), lod, m);
    }
    const float3 albedo = m.albedo * (1.0f - m.metallic);
    float3 radiance = m.emission;
    if (!sun_ray)
    {
        radiance += eval_sun(s.position, s.geo_normal, s.normal, -dir, albedo, -1.0f, 0.0f, no_drawn_lod());
    }
    else
    {
        const float3 sun = eval_sun_unshadowed(s.geo_normal, s.normal, -dir, albedo, -1.0f, 0.0f);
        const bool shadows = (globals.sun_flags & TAU_SUN_SHADOWS) != 0u;
        if (any(sun > 0.0f) && (!shadows || trace_visible(offset_ray_origin(s.position, s.geo_normal),
                                                          globals.sun_dir.xyz, 1e5f, TAU_RAY_MASK_SHADOW)))
        {
            radiance += sun;
        }
    }
    radiance += eval_local_lights_lambert<1, 0>(lights, s.position, s.geo_normal, s.normal, albedo, shadowed_lights);

    float3 irradiance;
    if (globals.gi != 0)
    {
        // the lookup's offset clipped by a short ray: it never crosses the floor under the hit
        GiData* gi = gi_data();
        float t;
        const float3 towards = normalize(s.normal * TAU_GI_PROBE_NORMAL_BIAS - dir * TAU_GI_PROBE_VIEW_BIAS);
        trace_occluder(offset_ray_origin(s.position, s.geo_normal), towards, TAU_REFL_BIAS_RAY, TAU_RAY_MASK_OPAQUE, t);
        irradiance = sample_irradiance_clipped(gi, s.position, s.normal, -dir, 0.5f * t) / gi_world_exposure(gi);
    }
    else
    {
        irradiance = sky_irradiance_over_pi(s.normal) * globals.ambient_scale;
    }
    return radiance + m.albedo * irradiance;
}
