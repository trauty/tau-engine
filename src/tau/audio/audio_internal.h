#pragma once

#include "tau/defines.h"

namespace tau { struct world_t; }

namespace tau::audio::detail
{
    // device: open the default one; without it, or when there is none, update() mixes
    void init(bool device);
    // before the assets go
    void shutdown();

    // the buses as new
    void begin_play();
    // everything ends
    void end_play();
    // after the world's update: what this frame wants, to the mixer
    void update(const world_t& world, f64 real_dt);
} // namespace tau::audio::detail
