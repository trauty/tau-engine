#include "tau/game_library.h"

#include "tau/engine.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/rhi/context.h"

#include <string_view>
#include <vector>

namespace tau::game_library
{
    namespace
    {
        // both generated into every game library by its build, see tau_stamp.lua
        using stamp_fn = const char* (*)();
        using load_vulkan_fn = void (*)(VkInstance instance, VkDevice device);

        // closed while their jobs still ran
        std::vector<game_library_t> g_retired;

        void free_now(game_library_t& lib)
        {
            modules::release(lib.module);
            os::free_lib(lib.handle);
            lib = {};
        }

        void discard(game_library_t& lib)
        {
            modules::remove_registrations(lib.module);
            free_now(lib);
        }
    } // namespace

    bool open(const std::string& path, game_library_t& out)
    {
        out = {};
        out.handle = os::load_lib(path.c_str());
        if (!out.handle)
        {
            TAU_LOG_ERROR("ENGINE", "Failed to load the game library {}: {}", path, os::lib_error());
            return false;
        }
        out.module = os::module_base_of_lib(out.handle);

        const os::address_range_t range = os::module_range_of_lib(out.handle);
        if (!modules::track(out.module, range.begin, range.end))
        {
            TAU_LOG_WARN("ENGINE", "Too many game libraries loaded at once: unloading {} will not wait for its jobs",
                         path);
        }

        const auto stamp_of = reinterpret_cast<stamp_fn>(os::get_proc_address(out.handle, "tau_game_engine_stamp"));
        const char* stamp = stamp_of ? stamp_of() : nullptr;
        if (!stamp || std::string_view(stamp) != engine::build_stamp())
        {
            TAU_LOG_ERROR("ENGINE",
                          "The game library was built against a different engine build (library: {}, engine: {}). "
                          "Build the engine and the project again.",
                          stamp ? stamp : "none", engine::build_stamp());
            discard(out);
            return false;
        }

        const auto load_vulkan =
            reinterpret_cast<load_vulkan_fn>(os::get_proc_address(out.handle, "tau_game_load_vulkan"));
        if (!load_vulkan)
        {
            TAU_LOG_ERROR("ENGINE", "{} is not a tau game library, it has no tau_game_load_vulkan", path);
            discard(out);
            return false;
        }
        load_vulkan(renderer::ctx.instance, renderer::ctx.device);
        return true;
    }

    bool close(game_library_t& lib, u32_t timeout_ms)
    {
        if (!lib.handle) { return true; }

        const std::string removed = modules::remove_registrations(lib.module);
        if (!modules::wait_jobs(lib.module, timeout_ms))
        {
            TAU_LOG_WARN("ENGINE",
                         "The game library's jobs still ran after {} ms, it unloads once they end (released {})",
                         timeout_ms, removed.empty() ? "nothing" : removed);
            g_retired.push_back(lib);
            lib = {};
            return false;
        }

        free_now(lib);
        TAU_LOG_INFO("ENGINE", "Unloaded the game library (released {})", removed.empty() ? "nothing" : removed);
        return true;
    }

    u32_t free_retired()
    {
        u32_t freed = 0;
        for (auto it = g_retired.begin(); it != g_retired.end();)
        {
            if (modules::jobs_of(it->module) != 0)
            {
                ++it;
                continue;
            }
            free_now(*it);
            it = g_retired.erase(it);
            freed++;
            TAU_LOG_INFO("ENGINE", "Unloaded a retired game library, its jobs ended");
        }
        return freed;
    }
} // namespace tau::game_library
