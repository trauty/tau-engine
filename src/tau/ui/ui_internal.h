#pragma once

#include "tau/defines.h"

namespace tau { struct world_t; }

namespace tau::ui::detail
{
    // Stop: every instance is closed
    void end_play();
    // before its fixed steps: what the player does, on what was on the screen
    void take_input(world_t& world, f32 real_dt);
    // after the world's update: the world's screens and what code opened, laid out and drawn
    void update(world_t& world, f32 real_dt);
    // before the assets go
    void shutdown();
} // namespace tau::ui::detail
