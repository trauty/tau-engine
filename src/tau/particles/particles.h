#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/particles/effect.h"

namespace tau { struct world_t; }

// sprites simulated on the GPU, in Play and by the game's clock; nothing comes back from them (no collisions with
// physics, no events)
namespace tau::particles
{
    struct burst_desc_t
    {
        vec3 at;
        // the emitters' +y: a hit's normal
        vec3 up = {0.0f, 1.0f, 0.0f};
        // what they start with on top, metres per second: the thing's that was hit
        vec3 velocity;
        // of sizes, distances and speeds
        f32 scale = 1.0f;
        // of the emitters' bursts and rates
        f32 amount = 1.0f;
    };

    // the effect once at a place, on its own from then on: the emitters' bursts, and the rate of those with a duration.
    // One not loaded yet shows nothing
    TAU_ENGINE_API void burst(world_t& world, data_ref_t<particle_effect_t> effect, const burst_desc_t& desc);

    struct stats_t
    {
        // slots of living particles (whole blocks of them), those the GPU holds
        u32 alive = 0;
        u32 slots = 0;
        u32 rings = 0;
        // sources and bursts still bearing some
        u32 playing = 0;
    };
    TAU_ENGINE_API stats_t stats(const world_t& world);
} // namespace tau::particles
