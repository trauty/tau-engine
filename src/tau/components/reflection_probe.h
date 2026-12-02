#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    // a reflection probe: the entity's box (the unit cube scaled by the transform) is where it applies and the proxy
    // its reflections are projected onto; captured at runtime from the capture point (ray traced, refreshed in turn).
    // Inside the box it replaces the specular ambient, outside it fades out over `fade` metres; overlapping probes:
    // the smaller box wins
    struct TAU_ENGINE_API reflection_probe_t
    {
        // from the box's centre, metres along its axes (not scaled with it); must be in open space
        vec3 capture_offset = {0.0f, 0.0f, 0.0f};
        f32 fade = 0.5f;
    };
} // namespace tau
