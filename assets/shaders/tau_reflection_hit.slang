// a reflection ray's hit off screen, shaded (reflect_trace.slang, refl_probe.slang): emission + the hit model
// (tau_hit_light.slang), a shaded class's shade() in its place; the textures from the ray's cone, the interpolated
// normal; raw radiance
module tau_reflection_hit;

import tau_classes;
import tau_decals;
import tau_globals;
import tau_glow;
import tau_hit_light;
import tau_lighting;
import tau_trace;

#include "tau/rhi/shader_shared.h"

public struct HitShade
{
    public float3 radiance;  // emission and the lights', raw; a shaded class: all of it
    public float3 albedo;    // for the caller to add, x the irradiance around the hit (hit_ambient)
    public float3 n;         // the interpolated normal
    public HitMirror mirror; // for the caller to trace, what it reflects
}

// free: hit_free_space (a shaded class's ambient); footprint: the ray's width at the hit (m); exposure: what the result
// is viewed at (a shaded class's exposure()); VIS: VIS_FILTER (the screen's shadows) or VIS_RAYS (a probe capture:
// nothing that follows the view)
public HitShade shade_reflection_hit<let VIS : int>(TraceHit hit, float3 dir, float3 free, float footprint,
                                                    LightRefs lights, uint shadowed_lights, DecalRefs decals,
                                                    float exposure)
{
    HitShade h;
    h.albedo = 0.0f;
    h.mirror = no_mirror();
    const SurfaceInput s = hit_surface(hit, dir, false);
    h.n = s.normal;
    float3 axis_x, axis_y;
    const GradLod lod = hit_cone_lod(hit, dir, footprint, axis_x, axis_y);
    const MaterialRow row = hit_row(hit.instance);
    MaterialSample m = any_surface(row.material_class, row.data, s, lod);
    const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
    m.emission *= VIS == VIS_RAYS ? instance_steady_glow(inst.flags) : instance_glow(inst.flags);
    if (decals.count != 0u)
    {
        // a light-backed decal's glow shows as it is: a mirror sees the decal, not its light; no parallax
        apply_decals(decals, decals.center, s, axis_x, axis_y, decal_receive(inst), lod, m, false);
    }
    if (class_shaded(row.material_class))
    {
        const HitLight<VIS> light = hit_light<VIS>(s, dir, free, lights, shadowed_lights, exposure);
        h.radiance = m.emission + any_shade(row.material_class, row.data, s, m, lod, light);
        return h;
    }
    h.mirror = hit_mirror(s.geo_normal, s.normal, dir, m.albedo, m.roughness, m.metallic);
    h.radiance = reflection_hit_model<VIS>(m.emission, s.position, s.geo_normal, s.normal, dir, m, lights,
                                           shadowed_lights, h.albedo);
    return h;
}
