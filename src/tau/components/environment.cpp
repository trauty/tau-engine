#include "tau/components/environment.h"

#include "tau/assets/texture.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_environment(ctx_t& ctx)
    {
        component<environment_t>(ctx, "Environment")
            .field<&environment_t::sky_color>("Sky Color")
            .field<&environment_t::sky_intensity>("Sky Intensity (nits)")
            .field<&environment_t::sky_texture>("Sky HDRI")
            .field<&environment_t::sky_rotation>("Sky Rotation (deg)")
            .field<&environment_t::shadow_distance>("Shadow Distance (m)")
            .field<&environment_t::probe_spacing>("Probe Spacing (m)")
            .field<&environment_t::sun>("Sun");
    }
} // namespace tau::reflection
