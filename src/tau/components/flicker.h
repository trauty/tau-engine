#pragma once

#include "tau/curve.h"
#include "tau/defines.h"

namespace tau
{
    enum class flicker_pattern_e : u8
    {
        TUBE,
        CONTACT,
        FIRE,
        PULSE,
        CURVE,
    };

    // a lamp that does not burn evenly: the lights (not directional ones) and the glow of the meshes at the entity and
    // under it dim together; one further down flickers its own. A function of the world's time alone. What the lamp
    // lights directly follows it at once; bounced light (all the light of a mesh that only glows) and reflection
    // probes follow a slow one, of a quick one they see the average
    struct TAU_ENGINE_API flicker_t
    {
        flicker_pattern_e pattern = flicker_pattern_e::TUBE;
        // CURVE: how bright it is (0-1) over one round
        curve_t curve;
        // times the pattern's own pace; CURVE: rounds a second. One per lamp: a change jumps to another place in it
        f32 speed = 1.0f;
        // how much of the light goes at the pattern's darkest
        f32 depth = 1.0f;
        // lamps with the same one flicker in step, 0: each its own
        u32 seed = 0;
    };
} // namespace tau
