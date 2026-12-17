#include "tau/components/irradiance_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_irradiance_volume(types_t& types)
    {
        component<irradiance_volume_t>(
            types, icon("irradiance_volume"),
            tooltip("A grid of GI probes filling the entity's box (the unit cube scaled by the transform) for "
                    "interiors the camera's cascades are too coarse for. Inside the box it wins over them, outside "
                    "it blends into them over one probe step; overlapping volumes: the finer one wins"))
            .field<&irradiance_volume_t::probes_x>(range(2, 24))
            .field<&irradiance_volume_t::probes_y>(range(2, 24))
            .field<&irradiance_volume_t::probes_z>(range(2, 24));
    }
} // namespace tau::reflection
