#include "tau/components/irradiance_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_irradiance_volume(ctx_t& ctx)
    {
        component<irradiance_volume_t>(ctx, "Irradiance Volume")
            .field<&irradiance_volume_t::probes_x>("Probes X")
            .field<&irradiance_volume_t::probes_y>("Probes Y")
            .field<&irradiance_volume_t::probes_z>("Probes Z");
    }
} // namespace tau::reflection
