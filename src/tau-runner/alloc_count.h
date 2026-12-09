#pragma once

#include "tau/defines.h"

// heap allocations through operator new, counted by the runner's replacement of it: on Linux every module of the
// process resolves to it; on Windows each module links its own, so nothing is counted there
namespace tau::runner::alloc_count
{
    struct counts_t
    {
        // every thread
        u64_t all = 0;
        u64_t bytes = 0;
        // the calling thread
        u64_t own = 0;
    };

    bool counting();
    // totals since the process started
    counts_t now();
} // namespace tau::runner::alloc_count
