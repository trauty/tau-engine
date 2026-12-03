// a reflection ray's hit off screen, shaded (reflect.slang, refl_probe.slang): emission + the hit model
// (tau_hit_light.slang), a shaded class's shade() in its place; the texture level from the ray's footprint, the
// interpolated normal; raw radiance
module tau_reflection_hit;

import tau_classes;
import tau_decals;
import tau_globals;
import tau_hit_light;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// footprint: the ray's width at the hit (m); exposure: what the result is viewed at (a shaded class's exposure());
// dir_light_ray: the directional light's shadow from a ray, not the cascades that follow the camera (a probe capture
// doesn't change with the view)
public float3 shade_reflection_hit(TraceHit hit, float3 dir, float footprint, LightRefs lights, uint shadowed_lights,
                                   DecalRefs decals, float exposure, bool dir_light_ray = false)
{
    const SurfaceInput s = hit_surface(hit, dir, false);
    const FixedLod lod = FixedLod(clamp(log2(max(footprint * 512.0f, 1.0f)), 0.0f, 10.0f));
    const MaterialRow row = hit_row(hit.instance);
    MaterialSample m = any_surface(row.material_class, row.data, s, lod);
    if (decals.count != 0u)
    {
        // a light-backed decal's glow shows as it is: a mirror sees the decal, not its light
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        apply_decals(decals, globals.camera_pos.xyz, s, float3(0.0f), float3(0.0f), decal_receive(inst), lod, m);
    }
    if (class_shaded(row.material_class))
    {
        const HitLight<0> light = hit_light<0>(s, dir, lights, shadowed_lights, dir_light_ray, exposure);
        return m.emission + any_shade(row.material_class, row.data, s, m, lod, light);
    }
    return reflection_hit_model(m.emission, s.position, s.geo_normal, s.normal, dir, m, lights, shadowed_lights,
                                dir_light_ray);
}
