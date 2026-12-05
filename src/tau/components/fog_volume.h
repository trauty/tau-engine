#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    enum class fog_shape_e : u8_t
    {
        BOX,
        // the ellipsoid inside the box
        ELLIPSOID,
    };

    enum class fog_mode_e : u8_t
    {
        // the shape's density (edge fade, value noise) evaluated where it is read; seen through the froxels
        ANALYTIC,
        // layered noise baked into a density texture over the box (rebaked while animated), its light's
        // transmittance in grids of its own; ray-marched per pixel (volumetrics.dense_per_pixel)
        DENSE,
    };

    // a fog volume: the entity's box (the unit cube scaled by the transform), or the ellipsoid inside it, holds a
    // medium of its own on top of the environment's height fog; analytic ones are seen through the froxels around the
    // main view, dense ones are ray-marched per pixel
    struct TAU_ENGINE_API fog_volume_t
    {
        fog_shape_e shape = fog_shape_e::BOX;
        fog_mode_e mode = fog_mode_e::ANALYTIC;
        // extinction per metre inside
        f32 density = 0.1f;
        // multiplies: the share of the extinction that scatters
        vec3 albedo = {0.9f, 0.9f, 0.9f};
        // nits per metre at full density, x emission_color
        f32 emission = 0.0f;
        vec3 emission_color = {1.0f, 1.0f, 1.0f};
        // Henyey-Greenstein g, -0.95..0.95: > 0 scatters forward (bright looking towards a light)
        f32 anisotropy = 0.0f;
        // the share of the shape's radius the density fades in over from its surface; 0: a hard edge
        f32 edge = 0.2f;
        // noise over the density (analytic: value noise, dense: billows): cycles per metre (0: none) and the share it
        // takes away at most
        f32 noise_frequency = 0.0f;
        f32 noise_amount = 0.0f;

        // dense only: the density texture's voxel edge in metres (at most 128 voxels per axis)
        f32 voxel_size = 0.25f;
        // the billows' noise octaves, 1..6
        u32_t octaves = 4;
        // the share of space the billows fill, 0..1
        f32 coverage = 0.6f;
        // the fine noise eroding the billows' edges, 0..1
        f32 detail = 0.3f;
        // the density falling from the box's bottom to its top: 0 even, 1 none left at the top (ground fog)
        f32 height_gradient = 0.0f;
        // the noise drifting through the shape, metres per second in world space
        vec3 wind = {0.0f, 0.0f, 0.0f};
        // the fine noise drifting against the coarse at this speed (m/s): the billows churn instead of sliding as one
        f32 evolution = 0.0f;
    };
} // namespace tau
