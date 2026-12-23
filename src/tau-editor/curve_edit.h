#pragma once

#include "tau/defines.h"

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
    // a plot's height in rows
    inline constexpr f32 CURVE_LINES = 4.0f;
    inline constexpr f32 GRADIENT_LINES = 1.6f;

    // true: changed. The keys stay in their order; numbers: theirs below the plot
    bool draw(world_t& world, const char* label, curve_t& curve, bool numbers = true);
    bool draw(world_t& world, const char* label, gradient_t& gradient, bool numbers = true);
} // namespace tau::editor::curve_edit
