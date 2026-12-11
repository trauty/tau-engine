#pragma once

#include "tau/defines.h"

namespace tau
{
    struct TAU_ENGINE_API irradiance_volume_t
    {
        u32 probes_x = 10;
        u32 probes_y = 10;
        u32 probes_z = 10;
    };
} // namespace tau
