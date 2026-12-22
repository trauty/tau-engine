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
    using quit_callback_t = std::function<void()>;

#ifdef NDEBUG
    inline constexpr bool DEBUG_BUILD = false;
#else
    inline constexpr bool DEBUG_BUILD = true;
#endif

    // used where the GPU has it; off: the fallback on any GPU
    struct gpu_features_t
    {
        bool ray_query = true;
        bool mesh_shader = true;
    };

    // the flags every host reads
    struct args_t
    {
        renderer::settings::args_t settings;
        gpu_features_t gpu;
    };
    // --preset=NAME, --set PATH=VALUE, --no-ray-query, --no-mesh-shader, --compat (both); i moves past what it took
    TAU_ENGINE_API bool take_arg(i32 argc, char** argv, i32& i, args_t& out);
    // for a host's usage line
    TAU_ENGINE_API const char* args_usage();

    struct engine_config_t
    {
        // window title, host:// folder (vfs.h)
        std::string name = "tau";
        i32 window_width = 1280;
        i32 window_height = 720;
        // + sync validation
        bool validation = DEBUG_BUILD;
        // no window / SDL video
        bool headless = false;
        // play through the default sound device (never headless); off: mixed by the frame clock, not heard
        bool audio = true;
        // no OS decorations: the app draws its title bar and publishes it (window::set_title_bar); games keep the OS's
        bool custom_title_bar = false;
        // load librenderdoc (an injected one is always used)
        bool renderdoc = false;
        // pipelines capture their compiler statistics, uncached (measurement runs), see measure::shader_stats
        bool shader_stats = false;
        // take_arg's
        args_t args;
        // release games: INFO; tools ask for debug
        log::level_e log_level = DEBUG_BUILD ? log::level_e::LOG_DEBUG : log::level_e::LOG_INFO;
    };

    TAU_ENGINE_API bool init(const engine_config_t& config);
    TAU_ENGINE_API void run();
    // queued loads fail, running jobs finish, threads end; shutdown() calls it
    // call it earlier while the world and game library are still there
    TAU_ENGINE_API void stop_jobs();
    TAU_ENGINE_API bool shutdown();

    TAU_ENGINE_API void exit();

    TAU_ENGINE_API std::string get_game_name();

    // game libraries must match (game::library_stamp)
    TAU_ENGINE_API const char* build_stamp();
    TAU_ENGINE_API const char* version();

    // the old world's game library must still be loaded
    // keep_render_scene: hot reload, slots kept, diffed by guid
    TAU_ENGINE_API world_t& reset_world(bool keep_render_scene = false);
    TAU_ENGINE_API world_t& get_active_world();

    TAU_ENGINE_API void set_event_callback(event_callback_t cb);
    TAU_ENGINE_API void set_ui_callback(ui_callback_t cb);
    TAU_ENGINE_API void set_post_render_callback(post_render_callback_t cb);
    // what game::quit() does; none: exit()
    TAU_ENGINE_API void set_quit_callback(quit_callback_t cb);
} // namespace tau::engine