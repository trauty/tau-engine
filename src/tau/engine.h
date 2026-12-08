#pragma once
#include "defines.h"
#include "tau/log.h"
#include "tau/render/settings.h"
#include "tau/world.h"

#include <functional>

union SDL_Event;

namespace tau::engine
{
    using event_callback_t = std::function<bool(const SDL_Event&)>;
    using ui_callback_t = std::function<void()>;
    using post_render_callback_t = std::function<void()>;

#ifdef NDEBUG
    inline constexpr bool DEBUG_BUILD = false;
#else
    inline constexpr bool DEBUG_BUILD = true;
#endif

    struct engine_config_t
    {
        // window title, user:// folder
        std::string name = "tau";
        i32 window_width = 1280;
        i32 window_height = 720;
        // + sync validation
        bool validation = DEBUG_BUILD;
        // no window / SDL video
        bool headless = false;
        // load librenderdoc (an injected one is always used)
        bool renderdoc = false;
        // --preset / --set from the command line
        renderer::settings::args_t settings;
        // release games skip debug lines; tools (editor, runner) ask for debug
        log::level_e log_level = DEBUG_BUILD ? log::level_e::LOG_DEBUG : log::level_e::LOG_INFO;
    };

    TAU_ENGINE_API bool init(const engine_config_t& config);
    TAU_ENGINE_API void run();
    // the start of shutdown: queued loads fail, running jobs finish, the job threads end (a later kick runs on its
    // caller). shutdown() calls it; call it earlier while the world and game library jobs may use are still there
    TAU_ENGINE_API void stop_jobs();
    TAU_ENGINE_API bool shutdown();

    TAU_ENGINE_API void exit();

    TAU_ENGINE_API std::string get_game_name();

    // a game library must be built against the same, see tau::game::library_stamp
    TAU_ENGINE_API const char* build_stamp();
    TAU_ENGINE_API const char* version();

    // ends Play in the old world and destroys it, so its game library must still be loaded
    // keep_render_scene: a hot reload, the fresh world takes the render scene over (slots kept, diffed by guid)
    TAU_ENGINE_API world_t& reset_world(bool keep_render_scene = false);
    TAU_ENGINE_API world_t& get_active_world();

    TAU_ENGINE_API void set_event_callback(event_callback_t cb);
    TAU_ENGINE_API void set_ui_callback(ui_callback_t cb);
    TAU_ENGINE_API void set_post_render_callback(post_render_callback_t cb);
} // namespace tau::engine