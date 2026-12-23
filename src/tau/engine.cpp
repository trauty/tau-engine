#include "engine.h"

#include "tau/asset.h"
#include "tau/asset_types.h"
#include "tau/audio/audio_internal.h"
#include "tau/cpu_timers.h"
#include "tau/defines.h"
#include "tau/game.h"
#include "tau/input.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/options.h"
#include "tau/particles/particles.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
#include "tau/render/classes.h"
#include "tau/render/frame.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/rhi/context.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderdoc.h"
#include "tau/save.h"
#include "tau/time.h"
#include "tau/ui/ui_internal.h"
#include "tau/vfs.h"
#include "tau/window.h"
#include "tau/world.h"

// clang-format off
#include "tau/rhi/vulkan.h"
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <filesystem>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <memory>
#include <utility>
#include <vector>
// clang-format on

namespace tau::engine
{
    namespace
    {
        std::string game_name;
        std::unique_ptr<world_t> active_world;
        bool is_running = true;

        event_callback_t user_event_cb;
        ui_callback_t user_ui_cb;
        post_render_callback_t user_post_render_cb;
        quit_callback_t user_quit_cb;

        // init's failure path once threads and SDL may run: the job threads must be joined
        bool init_failed(SDL_Window* window)
        {
            if (window) { SDL_DestroyWindow(window); }
            tau::jobs::shutdown();
            SDL_Quit();
            tau::log::shutdown();
            return false;
        }
    } // namespace

    bool take_arg(i32 argc, char** argv, i32& i, args_t& out)
    {
        const std::string_view arg = argv[i];
        if (arg == "--no-ray-query" || arg == "--compat") { out.gpu.ray_query = false; }
        if (arg == "--no-mesh-shader" || arg == "--compat") { out.gpu.mesh_shader = false; }
        if (arg == "--no-ray-query" || arg == "--no-mesh-shader" || arg == "--compat") { return true; }
        return renderer::settings::take_arg(argc, argv, i, out.settings);
    }

    const char* args_usage()
    { return "[--preset=NAME] [--set PATH=VALUE] [--no-ray-query] [--no-mesh-shader] [--compat]"; }

    bool init(const engine_config_t& config)
    {
        game_name = config.name;
        tau::vfs::init(game_name);

        tau::log::init();
        tau::log::set_level(config.log_level);

        // a release build has no console to print to, so without this a crash leaves nothing behind
        // named after the process, as the editor and a game can share a bin directory
        // read-only bin dir (installed game): host://logs
        std::string bin_log_path;
        if (const char* base = SDL_GetBasePath())
        {
            bin_log_path = (std::filesystem::path(base) / "logs" / (config.name + ".log")).string();
        }
        if (bin_log_path.empty() || !tau::log::to_file(bin_log_path))
        {
            const std::string host_log_path = tau::vfs::resolve("host://logs/" + config.name + ".log");
            if (host_log_path.empty() || !tau::log::to_file(host_log_path))
            {
                TAU_LOG_WARN("ENGINE", "Could not open a log file at {} or {}", bin_log_path, host_log_path);
            }
            else if (!bin_log_path.empty())
            {
                TAU_LOG_INFO("ENGINE", "{} is not writable, logging to {}", bin_log_path, host_log_path);
            }
        }

        TAU_LOG_INFO("ENGINE", "Starting engine...");

        // guid map before any load
        tau::assets::register_engine_types();
        // each cooked tree beside the binary has its own map; a game tree only in a standalone game
        if (const std::string& cooked_root = tau::vfs::cooked_root(); !cooked_root.empty())
        {
            for (const std::string_view ns : {tau::vfs::ENGINE_NS, tau::vfs::GAME_NS})
            {
                const std::filesystem::path map = std::filesystem::path(cooked_root) / ns / tau::assets::GUID_MAP_FILE;
                std::error_code ec;
                if (std::filesystem::exists(map, ec)) { tau::assets::read_guid_map(map.generic_string()); }
            }
        }
        // the engine's list; a project mounted later loads its own before the pipelines' first build
        tau::renderer::classes::load();
        tau::nodes::load();
        tau::particles::load();

        tau::reflection::build();
        tau::jobs::init();

        // before SDL video and the Vulkan instance
        // RenderDoc's layer has no Wayland surface: X11 (XWayland), SDL_VIDEODRIVER still wins
        if (renderer::renderdoc::init(config.renderdoc, vfs::resolve("host://captures/" + config.name)))
        {
#ifdef __linux__
            if (!config.headless) { SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11"); }
#endif
        }

        // headless: no display, events still run the loop
        if (!SDL_Init(config.headless ? SDL_INIT_EVENTS : SDL_INIT_VIDEO))
        {
            TAU_LOG_FATAL("ENGINE", "SDL could not start: {}", SDL_GetError());
            return init_failed(nullptr);
        }
        // headless runs take no pads: a stick at rest still drifts
        if (!config.headless && !SDL_InitSubSystem(SDL_INIT_GAMEPAD))
        {
            TAU_LOG_WARN("ENGINE", "No gamepads: {}", SDL_GetError());
        }

        tau::input::detail::init();

        if (volkInitialize() != VK_SUCCESS)
        {
            TAU_LOG_FATAL("ENGINE", "volk initialization failed");
            return init_failed(nullptr);
        }

        SDL_Window* window = nullptr;
        std::vector<const char*> extensions;
        if (!config.headless)
        {
            const SDL_WindowFlags window_flags =
                SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | (config.custom_title_bar ? SDL_WINDOW_BORDERLESS : 0);
            window = SDL_CreateWindow(game_name.c_str(), config.window_width, config.window_height, window_flags);
            if (!window)
            {
                TAU_LOG_FATAL("ENGINE", "Could not create the window: {}", SDL_GetError());
                return init_failed(nullptr);
            }
            SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);

            u32 sdl_ext_count = 0;
            const char* const* sdl_extensions = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);
            if (!sdl_extensions)
            {
                TAU_LOG_FATAL("ENGINE", "No Vulkan surface extensions for the window: {}", SDL_GetError());
                return init_failed(window);
            }
            extensions.assign(sdl_extensions, sdl_extensions + sdl_ext_count);
        }
        tau::window::detail::init(window, config.custom_title_bar);

        renderer::context_config_t renderer_config = {
            .app_name = game_name,
            .validation = config.validation,
            .headless = config.headless,
            .shader_stats = config.shader_stats,
            .ray_query = config.args.gpu.ray_query,
            .mesh_shader = config.args.gpu.mesh_shader,
            .required_instance_exts = std::move(extensions),
        };

        if (!tau::renderer::init_context(renderer_config, window))
        {
            TAU_LOG_FATAL("ENGINE", "Failed to initialize renderer, aborting...");
            return init_failed(window);
        }
        // the preset default depends on the device's tier
        tau::renderer::settings::init(config.args.settings);
        tau::renderer::frame::init();

        active_world = std::make_unique<world_t>();

        // last: a failed start never leaves its thread behind
        tau::audio::detail::init(config.audio && !config.headless);

        return true;
    }

    void run()
    {
        tau::time::update();

        using stage_e = tau::cpu_timers::stage_e;
        while (is_running)
        {
            tau::cpu_timers::begin_frame();
            tau::cpu_timers::set(stage_e::WAIT);
            // minimised: nothing is presented, so no present paces the loop
            if (tau::window::minimized()) { SDL_WaitEventTimeout(nullptr, 16); }
            tau::renderer::frame::begin();

            tau::cpu_timers::set(stage_e::EVENTS);
            tau::time::update();

            tau::input::detail::prepare_update();

            static SDL_Event event;
            while (SDL_PollEvent(&event))
            {
                bool handled_by_user = false;
                if (user_event_cb) { handled_by_user = user_event_cb(event); }

                switch (event.type)
                {
                case SDL_EVENT_QUIT: is_running = false; break;
                case SDL_EVENT_WINDOW_RESIZED:
                    // the editor's floating panels are windows of their own
                    if (SDL_GetWindowFromEvent(&event) == tau::window::handle())
                    {
                        tau::renderer::frame::on_window_resized();
                    }
                    break;
                default: break;
                }

                tau::window::detail::process(event);
                tau::input::detail::process(event, handled_by_user);
            }

            // before game code: what finished loading is bound this frame, rebuilt pipelines too
            tau::cpu_timers::set(stage_e::ASSETS);
            tau::renderer::pipelines::update();
            tau::assets::update();

            tau::cpu_timers::set(stage_e::FIXED);
            tau::ui::detail::take_input(*active_world, static_cast<f32>(tau::time::get_dt()));
            active_world->advance(tau::time::get_dt());

            tau::cpu_timers::set(stage_e::UI);
            if (user_ui_cb) { user_ui_cb(); }

            // world and render time their own stages
            tau::cpu_timers::set(stage_e::NONE);
            active_world->update();
            {
                const tau::cpu_timers::scope_t stage(stage_e::SYSTEMS);
                tau::audio::detail::update(*active_world, tau::time::get_dt());
                tau::ui::detail::update(*active_world, static_cast<f32>(tau::time::get_dt()));
            }
            if (tau::game::detail::take_quit())
            {
                if (user_quit_cb) { user_quit_cb(); }
                else
                {
                    exit();
                }
            }

            tau::renderer::frame::render(*active_world);

            tau::cpu_timers::set(stage_e::POST_RENDER);
            if (user_post_render_cb) { user_post_render_cb(); }
            tau::cpu_timers::set(stage_e::NONE);

            FrameMark;
        }
    }

    void stop_jobs()
    {
        tau::assets::stop_loading();

        // running loaders / frame jobs finish, unbounded
        while (!tau::jobs::wait_idle(1000))
        {
            TAU_LOG_INFO("ENGINE", "Waiting for {} running job(s) to finish", tau::jobs::in_flight());
        }
        tau::save::flush();
        tau::jobs::shutdown();
    }

    bool shutdown()
    {
        TAU_LOG_INFO("ENGINE", "Stopping engine.");

        // before what jobs use goes, and before the device wait (loaders submit uploads)
        stop_jobs();
        vkDeviceWaitIdle(renderer::ctx.device);

        active_world.reset();
        tau::audio::detail::shutdown();
        tau::ui::detail::shutdown();
        tau::options::detail::shutdown();
        tau::reflection::shutdown();

        tau::renderer::frame::reset_assets();
        tau::assets::shutdown();
        tau::renderer::frame::shutdown();
        tau::renderer::shutdown_context();
        tau::input::detail::shutdown();
        tau::window::detail::shutdown();
        tau::renderer::classes::shutdown();
        tau::log::shutdown();

        tau::vfs::shutdown();

        return true;
    }

    void exit() { is_running = false; }

    std::string get_game_name() { return game_name; }

    world_t& reset_world(bool keep_render_scene)
    {
        renderer::render_scene_t* kept = keep_render_scene ? renderer::scene::detach(*active_world) : nullptr;
        // the old one goes first, two live worlds would both hold assets
        active_world.reset();
        active_world = std::make_unique<world_t>();
        if (kept) { renderer::scene::attach(*active_world, kept); }
        return *active_world;
    }

    world_t& get_active_world() { return *active_world; }

    void set_event_callback(event_callback_t cb) { user_event_cb = cb; }
    void set_ui_callback(ui_callback_t cb) { user_ui_cb = cb; }
    void set_post_render_callback(post_render_callback_t cb) { user_post_render_cb = cb; }
    void set_quit_callback(quit_callback_t cb) { user_quit_cb = cb; }
} // namespace tau::engine