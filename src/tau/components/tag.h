#pragma once

#include "tau/defines.h"

#include <string>

namespace tau
{
    struct TAU_ENGINE_API tag_t
    {
        static constexpr bool ALWAYS_ENABLED = true;

        std::string name = "Entity";
    };
} // namespace tau