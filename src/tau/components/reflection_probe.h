#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    // captured ray traced, refreshed in turn
    struct TAU_ENGINE_API reflection_probe_t
    {
        // metres, unscaled
        vec3 capture_offset = {0.0f, 0.0f, 0.0f};
        // metres
        f32 fade = 0.5f;
    };
} // namespace tau
