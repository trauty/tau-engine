#pragma once

#include "tau/defines.h"

namespace tau
{
    // a local irradiance volume: a grid of GI probes filling the entity's box (the unit cube scaled by the transform)
    // for interiors the camera's cascades are too coarse for; inside the box it wins over them, outside it blends
    // into them over one probe step. Overlapping volumes: the finer one wins
    struct TAU_ENGINE_API irradiance_volume_t
    {
        // probes along the box's x / y / z, 2 to 24 each
        u32_t probes_x = 10;
        u32_t probes_y = 10;
        u32_t probes_z = 10;
    };
} // namespace tau
