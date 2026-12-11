#pragma once

#include "tau/defines.h"

#include <string>
#include <string_view>

namespace tau::guid
{
    TAU_ENGINE_API u64 generate();

    TAU_ENGINE_API std::string to_string(u64 guid);
    TAU_ENGINE_API u64 from_string(std::string_view text);
} // namespace tau::guid
