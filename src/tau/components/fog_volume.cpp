#include "tau/components/fog_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_fog_volume(ctx_t& ctx)
    {
        enumeration<fog_shape_e>(ctx, "Fog Shape");
        component<fog_volume_t>(ctx, "Fog Volume")
            .field<&fog_volume_t::shape>("Shape")
            .field<&fog_volume_t::density>("Density (1/m)")
            .field<&fog_volume_t::albedo>("Albedo")
            .field<&fog_volume_t::emission>("Emission (nits/m)")
            .field<&fog_volume_t::emission_color>("Emission Color")
            .field<&fog_volume_t::anisotropy>("Anisotropy")
            .field<&fog_volume_t::edge>("Edge Fade")
            .field<&fog_volume_t::noise_frequency>("Noise Frequency (1/m)")
            .field<&fog_volume_t::noise_amount>("Noise Amount");
    }
} // namespace tau::reflection
