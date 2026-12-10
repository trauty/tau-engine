#pragma once

#include "defines.h"

// the wall clock (or the runner's fixed frame step) for the engine and tools; game code reads its world's tick_t
namespace tau::time
{
    void update();

    // since the first update
    TAU_ENGINE_API f64 get_time();
    // the last frame's
    TAU_ENGINE_API f64 get_dt();

    // non-zero: every update advances by exactly this, not the wall clock (repeatable runs), 0 = wall clock
    TAU_ENGINE_API void set_frame_step(f64 seconds);
} // namespace tau::time
