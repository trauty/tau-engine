#pragma once

// what world.cpp drives
namespace tau::co::detail
{
    struct scheduler_t;

    // false: none went on
    bool run_frame(scheduler_t& scheduler);
    bool run_step(scheduler_t& scheduler);
    // frees the ended ones: their locals' destructors are game code
    void flush(scheduler_t& scheduler);
    void stop(scheduler_t& scheduler);
    void destroy(scheduler_t* scheduler);
} // namespace tau::co::detail
