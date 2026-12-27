// the material at a ray hit, any class: the class list's switch, kept out of tau_trace so that tracing alone makes no
// pass a class pass
module tau_hit_material;

__exported import tau_material;
import tau_classes;
import tau_globals;
import tau_glow;
import tau_hit_light;
import tau_irradiance;
import tau_trace;

#include "tau/rhi/shader_shared.h"

public MaterialSample hit_material<L : ITexLookup>(uint instance, SurfaceInput s, L tex)
{
    const MaterialRow row = hit_row(instance);
    return any_surface(row.material_class, row.data, s, tex);
}

// the light of a GI ray's hit without a cache cell (no probe's ray reached it), x the world exposure: emission + the
// albedo at a coarse level x the probes, read in front of it (hit_free_space; from_ng: the surface the ray left)
public float3 uncached_hit(GiData* gi, TraceHit hit, float3 origin, float3 dir, float3 hit_ng, float3 from_ng,
                           bool fade_in)
{
    const MaterialSample m =
        hit_material(hit.instance, hit_surface(hit, dir, false), FixedLod(TAU_GI_GATHER_FALLBACK_LOD));
    const float3 at = origin + dir * hit.t + hit_free_space(probe_handoff(gi, origin), hit_ng, dir, hit.t, from_ng);
    const float glow = instance_steady_glow(getBufferAs<Instance>(globals.instances)[hit.instance].flags);
    return m.emission * (glow * gi_world_exposure(gi)) + gi_albedo(m) * sample_irradiance_far(gi, at, hit_ng, fade_in);
}
