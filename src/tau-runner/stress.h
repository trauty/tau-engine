#pragma once

#include "tau/defines.h"

namespace tau { struct world_t; }

// scene changes under load: --churn (spawn / remove / re-material / runtime meshes and lights, memory sampled) and
// --movers (renderers moved every frame), --animate-lights (every local light moved every frame)
namespace tau::runner::stress
{
    struct config_t
    {
        // runtime entities kept alive, as many replaced per second
        u32_t churn = 0;
        u32_t movers = 0;
        f32 mover_amplitude = 1.0f;
        bool animate_lights = false;
    };

    // once the scene is loaded
    void start(world_t& world, const config_t& config);
    // before the world's update
    void step(world_t& world, f32 dt);
    // prints the churn report; false: memory or a table kept growing, or a runtime mesh never resolved
    bool finish(world_t& world);
} // namespace tau::runner::stress
