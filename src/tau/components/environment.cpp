#include "tau/components/environment.h"

#include "tau/assets/texture.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_environment(ctx_t& ctx)
    {
        component<environment_t>(ctx)
            .tooltip("The scene's sky and directional light choice; the first one in a scene counts, none: these "
                     "defaults")
            .field<&environment_t::sky_color>("Sky Color")
            .color()
            .tooltip("Multiplies, not normalised")
            .field<&environment_t::sky_intensity>()
            .min(0.0)
            .logarithmic()
            .unit(units::NITS)
            .tooltip("The constant sky's radiance; with an HDRI the cosine-weighted mean over the upper hemisphere "
                     "(the same light on an upward surface)")
            .field<&environment_t::sky_texture>("Sky HDRI")
            .tooltip("An HDRI (texture kind hdri) x sky color x sky intensity; none: the constant sky")
            .field<&environment_t::sky_rotation>()
            .step(0.5)
            .unit(units::DEGREES)
            .tooltip("About +Y, turning the HDRI like an entity's yaw")
            .field<&environment_t::shadow_distance>()
            .min(0.0)
            .unit(units::METRES)
            .tooltip("How far the directional light's cascades reach, x the preset's distance scale")
            .field<&environment_t::probe_spacing>()
            .min(0.01)
            .unit(units::METRES)
            .tooltip("Between the GI's finest probes, x the preset's spacing scale; each coarser cascade doubles it")
            .field<&environment_t::fog_density>()
            .min(0.0)
            .step(0.001)
            .unit(units::PER_METRE)
            .tooltip("The height fog: extinction at and below the base height, falling off exponentially above. 0: "
                     "none")
            .field<&environment_t::fog_falloff>()
            .min(0.0)
            .unit(units::PER_METRE)
            .tooltip("Per metre above the base")
            .field<&environment_t::fog_base_height>()
            .step(0.1)
            .unit(units::METRES)
            .field<&environment_t::fog_albedo>()
            .color()
            .range(0.0, 1.0)
            .tooltip("The share of the extinction that scatters")
            .field<&environment_t::fog_anisotropy>()
            .range(-0.95, 0.95)
            .tooltip("Henyey-Greenstein g: > 0 scatters forward (bright looking towards the directional light)")
            .field<&environment_t::fog_emission>()
            .min(0.0)
            .unit(units::NITS_PER_METRE)
            .tooltip("At the fog density, x the emission color")
            .field<&environment_t::fog_emission_color>("Fog Emission Color")
            .color()
            .field<&environment_t::fog_distance>()
            .min(0.0)
            .unit(units::METRES)
            .tooltip("How far the volumetric fog is resolved (the froxels' far end), x the preset's distance scale; "
                     "the height fog continues past it analytically, fog volumes end there")
            .field<&environment_t::dir_light>("Directional Light")
            .tooltip("None: the brightest one");
    }
} // namespace tau::reflection
