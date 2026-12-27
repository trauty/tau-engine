#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    enum class force_shape_e : u8
    {
        // the whole world
        EVERYWHERE,
        BOX,
        ELLIPSOID,
    };

    // air in motion in the entity's box (the unit cube scaled by the transform) or the ellipsoid inside it. Particles
    // with a Force Fields step take on its speed. All of it adds up, also where fields overlap; a field without any
    // holds the air still
    struct TAU_ENGINE_API force_field_t
    {
        force_shape_e shape = force_shape_e::BOX;
        // the share of the shape's radius it fades in over from its surface
        f32 edge = 0.5f;
        // metres per second along the entity's axes
        vec3 wind = {0.0f, 0.0f, 2.0f};
        // metres per second around its +Y, counterclockwise from above
        f32 whirl = 0.0f;
        // metres per second towards its middle, < 0: away from it
        f32 pull = 0.0f;
        // the share of the entity's own motion the air goes along with: what a runner drags behind
        f32 carry = 0.0f;
        // the share of its speed that comes and goes in a pattern travelling with the wind: 0 steady, 1 from calm to
        // twice as fast
        f32 gusts = 0.0f;
        // metres from one gust to the next
        f32 gust_size = 8.0f;
        // plants (sway_t) are pressed out of the shape, as by a body in it (not EVERYWHERE)
        bool solid = false;
    };
} // namespace tau
