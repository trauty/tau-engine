#pragma once

#include "tau/defines.h"

#include <string>

namespace tau::jobs { struct counter_t; }

// code loaded at runtime (game libraries): what it registered and which jobs run it, so an unload leaves nothing
// pointing into it
namespace tau::modules
{
    // one per subsystem that keeps code pointers or objects of a module
    struct unload_hook_t
    {
        // for the unload log: "input listener(s)"
        const char* what = "";
        // drops the module's registrations, returns how many; its jobs may still run
        u32_t (*remove)(void* module_base) = nullptr;
        // frees what remove kept for those jobs: once none runs, before the module is unmapped
        void (*release)(void* module_base) = nullptr;
    };

    TAU_ENGINE_API void add_unload_hook(const unload_hook_t& hook);

    struct unload_hook_registrar_t
    {
        explicit unload_hook_registrar_t(const unload_hook_t& hook) { add_unload_hook(hook); }
    };

    // the tracked module (an open game library) an address lies in, nullptr for the engine, the executable and
    // anything untracked; lock-free, for per-call paths (kicks, pins)
    TAU_ENGINE_API void* base_of(const void* address);

    // game_library's side
    // from open until released; false if the table is full: its jobs are not counted then
    bool track(void* base, uintptr_t begin, uintptr_t end);
    // every hook's remove, "3 input listener(s), 1 hook(s)" for the log
    std::string remove_registrations(void* base);
    // until its jobs ended, helping with HIGH jobs only; false at the timeout
    bool wait_jobs(void* base, u32_t timeout_ms);
    u32_t jobs_of(void* base);
    // every hook's release, then untracked
    void release(void* base);

    namespace detail
    {
        // the job counter of the tracked module a job's code lies in, nullptr if none
        jobs::counter_t* job_counter_of(const void* code);
    } // namespace detail
} // namespace tau::modules
