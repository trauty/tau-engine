#pragma once

#include "tau/defines.h"

#include <string>

namespace tau::jobs { struct counter_t; }

// game libraries: what they registered and which jobs run their code, so an unload leaves nothing pointing in
namespace tau::modules
{
    // one per subsystem holding a module's code pointers or objects
    struct unload_hook_t
    {
        // log name: "input listener(s)"
        const char* what = "";
        // count removed; the module's jobs may still run
        u32_t (*remove)(void* module_base) = nullptr;
        // once its jobs ended, before unmapping
        void (*release)(void* module_base) = nullptr;
    };

    TAU_ENGINE_API void add_unload_hook(const unload_hook_t& hook);

    struct unload_hook_registrar_t
    {
        explicit unload_hook_registrar_t(const unload_hook_t& hook) { add_unload_hook(hook); }
    };

    // tracked game library, nullptr for engine / executable; lock-free
    TAU_ENGINE_API void* base_of(const void* address);

    // game_library's side
    // false when full: its jobs go uncounted
    bool track(void* base, uintptr_t begin, uintptr_t end);
    // log line: "3 input listener(s), 1 hook(s)"
    std::string remove_registrations(void* base);
    // helps with HIGH only
    bool wait_jobs(void* base, u32_t timeout_ms);
    u32_t jobs_of(void* base);
    void release(void* base);

    namespace detail { jobs::counter_t* job_counter_of(const void* code); } // namespace detail
} // namespace tau::modules
