#pragma once

#include "tau/defines.h"

// the screen noise's blue-noise tile (tau_noise.slang reads it through GlobalData.blue_noise)
namespace tau::renderer::noise
{
    void init();
    void shutdown();
    // sampled texture id
    u32_t blue_noise();
} // namespace tau::renderer::noise
