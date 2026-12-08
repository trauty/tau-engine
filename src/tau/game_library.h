#pragma once

#include "tau/defines.h"
#include "tau/os.h"

#include <string>

// close drops everything the library registered (modules.h)
namespace tau
{
    struct game_library_t
    {
        os::lib_handle_t handle = nullptr;
        void* module = nullptr;
    };

    namespace game_library
    {
        TAU_ENGINE_API bool open(const std::string& path, game_library_t& out);

        // world and reflection context gone first
        // false: its jobs outlived timeout_ms, retired until free_retired() unmaps it
        TAU_ENGINE_API bool close(game_library_t& lib, u32_t timeout_ms = 5000);
        // count unmapped
        TAU_ENGINE_API u32_t free_retired();
    } // namespace game_library
} // namespace tau
