#pragma once

namespace tau { struct world_t; }

namespace tau::ui::detail
{
    // Stop: every instance is closed
    void end_play();
    // after the world's update: the world's screens and what code opened, laid out and drawn
    void update(world_t& world);
    // before the assets go
    void shutdown();
} // namespace tau::ui::detail
