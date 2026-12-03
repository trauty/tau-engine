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
            .field<&environment_t::fog_density>("Fog Density (1/m)")
            .field<&environment_t::fog_falloff>("Fog Falloff (1/m)")
            .field<&environment_t::fog_base_height>("Fog Base Height (m)")
            .field<&environment_t::fog_albedo>("Fog Albedo")
            .field<&environment_t::fog_anisotropy>("Fog Anisotropy")
            .field<&environment_t::fog_emission>("Fog Emission (nits/m)")
            .field<&environment_t::fog_emission_color>("Fog Emission Color")
            .field<&environment_t::fog_distance>("Fog Distance (m)")
            .field<&environment_t::dir_light>("Directional Light");
    }
} // namespace tau::reflection
