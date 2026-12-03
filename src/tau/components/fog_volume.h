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

    // a fog volume: the entity's box (the unit cube scaled by the transform), or the ellipsoid inside it, holds a medium
    // of its own on top of the environment's height fog; seen through the froxels around the main view
    struct TAU_ENGINE_API fog_volume_t
    {
        fog_shape_e shape = fog_shape_e::BOX;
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
        // value noise over the density: cycles per metre (0: none) and the share it takes away at most
        f32 noise_frequency = 0.0f;
        f32 noise_amount = 0.0f;
    };
} // namespace tau
