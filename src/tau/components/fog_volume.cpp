#include "tau/components/fog_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool dense(const fog_volume_t& v) { return v.mode == fog_mode_e::DENSE; }
    } // namespace

    void reflect_fog_volume(types_t& types)
    {
        enumeration<fog_shape_e>(types).value<fog_shape_e::ELLIPSOID>(tooltip("The ellipsoid inside the box"));
        enumeration<fog_mode_e>(types)
            .value<fog_mode_e::ANALYTIC>(tooltip(
                "The shape's density (edge fade, value noise) evaluated where it is read; seen through the froxels"))
            .value<fog_mode_e::DENSE>(
                tooltip("Layered noise baked into a density texture over the box (rebaked while "
                        "animated), its light's transmittance in grids of its own; ray-marched per "
                        "pixel (volumetrics dense per pixel)"));
        component<fog_volume_t>(
            types, icon("fog_volume"),
            tooltip("The entity's box (the unit cube scaled by the transform), or the ellipsoid inside it, holds a "
                    "medium of its own on top of the environment's height fog"))
            .field<&fog_volume_t::shape>()
            .field<&fog_volume_t::mode>()
            .field<&fog_volume_t::density>(min(0.0), step(0.001), units::PER_METRE, tooltip("Extinction inside"))
            .field<&fog_volume_t::albedo>(color, range(0.0, 1.0), tooltip("The share of the extinction that scatters"))
            .field<&fog_volume_t::emission>(min(0.0), units::NITS_PER_METRE,
                                            tooltip("At full density, x the emission color"))
            .field<&fog_volume_t::emission_color>(label("Emission Color"), color)
            .field<&fog_volume_t::anisotropy>(
                range(-0.95, 0.95),
                tooltip("Henyey-Greenstein g: > 0 scatters forward (bright looking towards a light)"))
            .field<&fog_volume_t::edge>(
                label("Edge Fade"), range(0.0, 1.0),
                tooltip("The share of the shape's radius the density fades in over from its surface. 0: a hard edge"))
            .field<&fog_volume_t::noise_frequency>(
                min(0.0), units::PER_METRE,
                tooltip("Noise over the density (analytic: value noise, dense: billows), cycles per metre. 0: none"))
            .field<&fog_volume_t::noise_amount>(range(0.0, 1.0),
                                                tooltip("The share of the density the noise takes away at most"))
            .field<&fog_volume_t::voxel_size>(min(0.01), units::METRES,
                                              tooltip("The density texture's voxel edge (at most 128 voxels per axis)"),
                                              visible_if<&dense>)
            .field<&fog_volume_t::octaves>(range(1, 6), tooltip("The billows' noise octaves"), visible_if<&dense>)
            .field<&fog_volume_t::coverage>(range(0.0, 1.0), tooltip("The share of space the billows fill"),
                                            visible_if<&dense>)
            .field<&fog_volume_t::detail>(range(0.0, 1.0), tooltip("The fine noise eroding the billows' edges"),
                                          visible_if<&dense>)
            .field<&fog_volume_t::height_gradient>(
                range(0.0, 1.0),
                tooltip("The density falling from the box's bottom to its top: 0 even, 1 none left at the top (ground "
                        "fog)"),
                visible_if<&dense>)
            .field<&fog_volume_t::wind>(units::METRES_PER_SECOND,
                                        tooltip("The noise drifting through the shape, in world space"),
                                        visible_if<&dense>)
            .field<&fog_volume_t::evolution>(
                units::METRES_PER_SECOND,
                tooltip("The fine noise drifting against the coarse: the billows churn instead of sliding as one"),
                visible_if<&dense>);
    }
} // namespace tau::reflection
