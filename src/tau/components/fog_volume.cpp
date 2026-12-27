#include "tau/components/fog_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool dense(const fog_volume_t& v) { return v.mode == fog_mode_e::DENSE; }
        bool simulated(const fog_volume_t& v) { return v.mode == fog_mode_e::SIMULATED; }
        bool shaped(const fog_volume_t& v) { return !simulated(v); }
        bool baked(const fog_volume_t& v) { return v.mode != fog_mode_e::ANALYTIC; }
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
                        "pixel (volumetrics dense per pixel)"))
            .value<fog_mode_e::SIMULATED>(
                tooltip("Heavy fog that moves: Fog Sources in the box fill it, it sinks, runs around what stands in "
                        "its way, pools on the floor and gives way to force fields. Drawn as dense fog"));
        component<fog_volume_t>(
            types, icon("fog_volume"),
            tooltip("The entity's box (the unit cube scaled by the transform), or the ellipsoid inside it, holds a "
                    "medium of its own on top of the environment's height fog"))
            .field<&fog_volume_t::shape>(visible_if<&shaped>)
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
                tooltip("The share of the shape's radius the density fades in over from its surface. 0: a hard edge"),
                visible_if<&shaped>)
            .field<&fog_volume_t::noise_frequency>(
                min(0.0), units::PER_METRE,
                tooltip("Noise over the density (analytic: value noise, dense and simulated: billows), cycles per "
                        "metre. 0: none"))
            .field<&fog_volume_t::noise_amount>(range(0.0, 1.0),
                                                tooltip("The share of the density the noise takes away at most"))
            .field<&fog_volume_t::voxel_size>(min(0.01), units::METRES,
                                              tooltip("The density texture's voxel edge (at most 128 voxels per axis, "
                                                      "256 when simulated: there about half the cell size)"),
                                              visible_if<&baked>)
            .field<&fog_volume_t::octaves>(range(1, 6), tooltip("The billows' noise octaves"), visible_if<&baked>)
            .field<&fog_volume_t::coverage>(range(0.0, 1.0), tooltip("The share of space the billows fill"),
                                            visible_if<&baked>)
            .field<&fog_volume_t::detail>(range(0.0, 1.0), tooltip("The fine noise eroding the billows' edges"),
                                          visible_if<&baked>)
            .field<&fog_volume_t::height_gradient>(
                range(0.0, 1.0),
                tooltip("The density falling from the box's bottom to its top: 0 even, 1 none left at the top (ground "
                        "fog)"),
                visible_if<&dense>)
            .field<&fog_volume_t::wind>(units::METRES_PER_SECOND,
                                        tooltip("The noise drifting through the shape, in world space"),
                                        visible_if<&baked>)
            .field<&fog_volume_t::evolution>(
                units::METRES_PER_SECOND,
                tooltip("The fine noise drifting against the coarse: the billows churn instead of sliding as one"),
                visible_if<&baked>)
            .field<&fog_volume_t::cell_size>(
                min(0.05), units::METRES,
                tooltip("The cells the fog moves in (at most 128 per axis): half the size costs eight times as much. "
                        "Walls and gaps thinner than a cell still count"),
                visible_if<&simulated>)
            .field<&fog_volume_t::weight>(
                step(0.05), tooltip("How hard full fog is pulled down, in m/s^2: 0 floats, below 0 it rises"),
                visible_if<&simulated>)
            .field<&fog_volume_t::friction>(
                min(0.0), tooltip("How quickly it loses its speed, per second: 1 leaves a third after a second"),
                visible_if<&simulated>)
            .field<&fog_volume_t::drag>(
                min(0.0), step(0.01),
                tooltip("How strongly the force fields' air takes it along. 0: not at all; 0.01 to 0.1 where a breeze "
                        "for the plants blows through the room"),
                visible_if<&simulated>)
            .field<&fog_volume_t::fade_time>(min(0.0), units::SECONDS,
                                             tooltip("Until a third of the fog is left. 0: it stays"),
                                             visible_if<&simulated>)
            .field<&fog_volume_t::prewarm>(
                range(0.0, 300.0), units::SECONDS,
                tooltip("The fog has gathered for this long already when the scene starts (large volumes "
                        "catch up over the first seconds). 0: starts empty"),
                visible_if<&simulated>);
        component<fog_source_t>(types, icon("fog_source"),
                                tooltip("Gives fog to the simulated fog volumes (Fog Volume, mode Simulated) its shape "
                                        "reaches into: the entity's box or the ellipsoid inside it"))
            .field<&fog_source_t::shape>()
            .field<&fog_source_t::amount>(
                step(0.01), unit_t{"m\u00b3/s"},
                tooltip("Fog a second, whatever the shape's size. 0: off, below 0 it takes fog away"))
            .field<&fog_source_t::edge>(label("Edge Fade"), range(0.0, 1.0),
                                        tooltip("The share of the shape's radius it fades in over from its surface"));
    }
} // namespace tau::reflection
