#pragma once

namespace tau
{
    struct curve_t;
    struct gradient_t;
    struct world_t;
} // namespace tau

// curves and gradients in the Inspector: keys dragged on a plot, their numbers below it
namespace tau::editor::curve_edit
{
    void init();
    // true: changed. The keys stay in their order
    bool draw(world_t& world, const char* label, curve_t& curve);
    bool draw(world_t& world, const char* label, gradient_t& gradient);
} // namespace tau::editor::curve_edit
