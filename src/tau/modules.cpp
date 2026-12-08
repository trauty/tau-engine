#include "tau/modules.h"

#include "tau/jobs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <vector>

namespace tau::modules
{
    namespace
    {
        constexpr u32_t MAX_TRACKED = 16;

        struct range_t
        {
            uintptr_t begin = 0;
            uintptr_t end = 0;
            void* base = nullptr;
        };

        // a range is published whole and never freed, so a lock-free reader never sees a torn or freed one
        struct tracked_t
        {
            std::atomic<const range_t*> range{nullptr};
            jobs::counter_t jobs;
        };

        std::array<tracked_t, MAX_TRACKED> g_tracked;
        // entries ever used, the readers' scan length
        std::atomic<u32_t> g_used{0};
        // main thread only
        std::vector<std::unique_ptr<range_t>> g_ranges;

        std::vector<unload_hook_t>& hooks()
        {
            static std::vector<unload_hook_t> list;
            return list;
        }

        tracked_t* find(void* base)
        {
            if (base == nullptr) { return nullptr; }
            const u32_t used = g_used.load(std::memory_order_acquire);
            for (u32_t i = 0; i < used; i++)
            {
                const range_t* range = g_tracked[i].range.load(std::memory_order_acquire);
                if (range != nullptr && range->base == base) { return &g_tracked[i]; }
            }
            return nullptr;
        }

        tracked_t* find_address(const void* address)
        {
            const uintptr_t at = reinterpret_cast<uintptr_t>(address);
            const u32_t used = g_used.load(std::memory_order_acquire);
            for (u32_t i = 0; i < used; i++)
            {
                const range_t* range = g_tracked[i].range.load(std::memory_order_acquire);
                if (range != nullptr && at >= range->begin && at < range->end) { return &g_tracked[i]; }
            }
            return nullptr;
        }
    } // namespace

    void add_unload_hook(const unload_hook_t& hook) { hooks().push_back(hook); }

    void* base_of(const void* address)
    {
        const tracked_t* tracked = find_address(address);
        return tracked != nullptr ? tracked->range.load(std::memory_order_acquire)->base : nullptr;
    }

    bool track(void* base, uintptr_t begin, uintptr_t end)
    {
        if (base == nullptr || begin >= end) { return false; }

        for (u32_t i = 0; i < MAX_TRACKED; i++)
        {
            tracked_t& tracked = g_tracked[i];
            if (tracked.range.load(std::memory_order_relaxed) != nullptr) { continue; }

            tracked.jobs.store(0, std::memory_order_relaxed);
            g_ranges.push_back(std::make_unique<range_t>(range_t{begin, end, base}));
            tracked.range.store(g_ranges.back().get(), std::memory_order_release);
            if (i >= g_used.load(std::memory_order_relaxed)) { g_used.store(i + 1, std::memory_order_release); }
            return true;
        }
        return false;
    }

    std::string remove_registrations(void* base)
    {
        std::string removed;
        for (const unload_hook_t& hook : hooks())
        {
            const u32_t count = hook.remove ? hook.remove(base) : 0;
            if (count == 0) { continue; }
            if (!removed.empty()) { removed += ", "; }
            removed += std::to_string(count) + " " + hook.what;
        }
        return removed;
    }

    bool wait_jobs(void* base, u32_t timeout_ms)
    {
        tracked_t* tracked = find(base);
        return tracked == nullptr || jobs::wait(&tracked->jobs, timeout_ms);
    }

    u32_t jobs_of(void* base)
    {
        const tracked_t* tracked = find(base);
        return tracked != nullptr ? static_cast<u32_t>(std::max(tracked->jobs.load(std::memory_order_acquire), 0)) : 0;
    }

    void release(void* base)
    {
        for (const unload_hook_t& hook : hooks())
        {
            if (hook.release) { hook.release(base); }
        }
        if (tracked_t* tracked = find(base)) { tracked->range.store(nullptr, std::memory_order_release); }
    }

    namespace detail
    {
        jobs::counter_t* job_counter_of(const void* code)
        {
            tracked_t* tracked = find_address(code);
            return tracked != nullptr ? &tracked->jobs : nullptr;
        }
    } // namespace detail
} // namespace tau::modules
