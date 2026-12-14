#pragma once

#include "tau/defines.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer
{
    constexpr u32 MAX_SAMPLED_TEXTURES = 100000;
    // at 16384 the lighting kernels ran ~10 % slower on the 4070 (P15.4): raise only with a timing run
    constexpr u32 MAX_STORAGE_TEXTURES = 8192;
    constexpr u32 MAX_SAMPLERS = 32;

    // an image id holding nothing (shader_shared.h)
    constexpr u32 BINDLESS_NONE = TAU_BINDLESS_NONE;

    constexpr u32 MAX_FRAMES_IN_FLIGHT = 2;
} // namespace tau::renderer
