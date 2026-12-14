// a reflection ray's hit off screen, shaded (reflect.slang, refl_probe.slang): emission + the hit model
// (tau_hit_light.slang), a shaded class's shade() in its place; the textures from the ray's cone, the interpolated
// normal; raw radiance
module tau_reflection_hit;

import tau_classes;
import tau_decals;
import tau_globals;
import tau_hit_light;
import tau_lighting;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// footprint: the ray's width at the hit (m); decal_center: the decal grid's (the camera, a capture's point); exposure:
// what the result is viewed at (a shaded class's exposure()); VIS: VIS_FILTER (the screen's shadows) or VIS_RAYS (a
// probe capture: nothing that follows the view)
public float3 shade_reflection_hit<let VIS : int>(TraceHit hit, float3 dir, float footprint, LightRefs lights,
                                                  uint shadowed_lights, DecalRefs decals, float3 decal_center,
                                                  float exposure)
{
    const SurfaceInput s = hit_surface(hit, dir, false);
    float3 axis_x, axis_y;
    const GradLod lod = hit_cone_lod(hit, dir, footprint, axis_x, axis_y);
    const MaterialRow row = hit_row(hit.instance);
    MaterialSample m = any_surface(row.material_class, row.data, s, lod);
    if (decals.count != 0u)
    {
        // a light-backed decal's glow shows as it is: a mirror sees the decal, not its light; no parallax
        const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
        apply_decals(decals, decal_center, s, axis_x, axis_y, decal_receive(inst), lod, m, false);
    }
    if (class_shaded(row.material_class))
    {
        const HitLight<VIS> light = hit_light<VIS>(s, dir, lights, shadowed_lights, exposure);
        return m.emission + any_shade(row.material_class, row.data, s, m, lod, light);
    }
    return reflection_hit_model<VIS>(m.emission, s.position, s.geo_normal, s.normal, dir, m, lights, shadowed_lights);
}
