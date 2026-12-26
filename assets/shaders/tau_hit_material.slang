// the material at a ray hit, any class: the class list's switch, kept out of tau_trace so that tracing alone makes no
// pass a class pass
module tau_hit_material;

__exported import tau_material;
import tau_classes;
import tau_hit_light;
import tau_irradiance;
import tau_trace;

#include "tau/rhi/shader_shared.h"

public MaterialSample hit_material<L : ITexLookup>(uint instance, SurfaceInput s, L tex)
{
    const MaterialRow row = hit_row(instance);
    return any_surface(row.material_class, row.data, s, tex);
}
