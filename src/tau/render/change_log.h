#pragma once

#include "tau/defines.h"

#include <vector>

// ids changed (part slots, material rows), read by cursor; a consumer further behind than the log reads everything
namespace tau::renderer::change_log
{
    constexpr u32_t CAPACITY = 4096;
    constexpr u64_t NEVER = ~0ull;

    struct change_log_t
    {
        std::vector<u32_t> ids;
        // the change count at ids[0], and in all
        u64_t base = 0;
        u64_t count = 0;
    };

    inline void push(change_log_t& log, u32_t id)
    {
        if (log.ids.size() >= CAPACITY)
        {
            log.base += log.ids.size();
            log.ids.clear();
        }
        log.ids.push_back(id);
        log.count++;
    }

    // appends the ids after `cursor`, returns the new cursor; complete false: they are gone
    inline u64_t since(const change_log_t& log, u64_t cursor, std::vector<u32_t>& out, bool& complete)
    {
        complete = cursor != NEVER && cursor >= log.base;
        if (complete) { out.insert(out.end(), log.ids.begin() + static_cast<i64>(cursor - log.base), log.ids.end()); }
        return log.count;
    }
} // namespace tau::renderer::change_log
