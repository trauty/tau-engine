#pragma once

#include "tau/nodes/library.h"

#include <vector>

namespace tau::nodes::detail
{
    std::vector<def_t> maths();
    // what a graph's owner knows of the moment (moment_t)
    std::vector<def_t> frame_nodes();
} // namespace tau::nodes::detail
