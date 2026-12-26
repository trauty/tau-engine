#include "tau/asset.h"
#include "tau/engine.h"
#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/options.h"
#include "tau/os.h"
#include "tau/particles/particles.h"
#include "tau/project.h"
#include "tau/reflection.h"
#include "tau/render/classes.h"
#include "tau/rhi/pipelines.h"
#include "tau/scene_internal.h"
#include "tau/vfs.h"
#include "tau/world.h"

#include <SDL3/SDL_main.h>

#ifndef TAU_STATIC_LINK
    #include "tau/game_library.h"
#endif

int main(int argc, char* argv[])
{
    tau::project_t project;
#ifdef TAU_STATIC_LINK
    // a standalone game: no project file or argument, the cook put the project's runtime part beside its assets
    const std::filesystem::path runtime_file =
        tau::os::executable_dir() / "assets" / tau::vfs::GAME_NS / tau::project::RUNTIME_FILE;
    const bool have_project = tau::project_t::load_runtime(runtime_file, project);
    const i32 first_arg = 1;
#else
    const bool have_project = argc >= 2 && tau::project_t::load(argv[1], project);
    if (argc >= 2 && !have_project)
    {
        TAU_LOG_FATAL("ENGINE", "Failed to load project file: {}", argv[1]);
        return -1;
    }
    const i32 first_arg = have_project ? 2 : 1;
#endif

    // names the window and the host:// folder
    tau::engine::engine_config_t config{.name = have_project ? project.project_name : "tau"};
    for (i32 i = first_arg; i < argc; i++)
    {
        const std::string_view arg = argv[i];
        constexpr std::string_view level_arg = "--log-level=";
        if (arg.starts_with(level_arg))
        {
            if (!tau::log::parse_level(arg.substr(level_arg.size()), config.log_level))
            {
                TAU_LOG_WARN("ENGINE", "Unknown log level: {} (trace, debug, info, warn, error, fatal)", argv[i]);
            }
            continue;
        }
        if (!tau::engine::take_arg(argc, argv, i, config.args))
        {
            TAU_LOG_WARN("ENGINE", "Unknown argument: {}", argv[i]);
        }
    }

    if (!tau::engine::init(config)) { return -1; }

    // engine::init() already mounted the cooked trees beside the binary and read their guid maps
#ifdef TAU_STATIC_LINK
    if (have_project) { tau::project::apply(project); }
    else
    {
        TAU_LOG_ERROR("ENGINE", "No {} beside the game's assets: running with the default project settings",
                      runtime_file.string());
    }
#else
    // a project adds its game tree; engine:// stays on the engine's own
    if (have_project)
    {
        tau::project::mount(project);
        // the project's class passes
        tau::renderer::classes::load();
        tau::nodes::load();
        tau::particles::load();
    }
#endif

    // every kernel of the mounted trees built once
    if (!tau::renderer::pipelines::freeze())
    {
        tau::engine::shutdown();
        return -1;
    }

    tau::world_t& world = tau::engine::get_active_world();

#ifndef TAU_STATIC_LINK
    tau::game_library_t game_lib;
    if (have_project)
    {
        if (!tau::game_library::open(project.lib_path.string(), game_lib))
        {
            tau::engine::shutdown();
            return -1;
        }
    }
    else
    {
        TAU_LOG_WARN("ENGINE",
                     "No project file given; running an empty world. Usage: tau-runtime <path-to-.tauproject>");
    }
#endif

    // game types first, else its components are dropped
    tau::reflection::build();
    // the game's types and actions are there, no frame yet
    tau::options::load();

    const std::string scene_path = tau::project::asset_path(project.settings.startup_scene);

    if (!scene_path.empty())
    {
        // the first frame shows the whole startup scene, before Play: TAU_ON_PLAY sees it
        tau::scene::load(world, scene_path);
        if (tau::scene::detail::complete(world, 600000))
        {
            tau::assets::wait_all(600000);
            TAU_LOG_INFO("ENGINE", "Loaded startup scene: {}", scene_path);
        }
        else
        {
            TAU_LOG_ERROR("ENGINE", "Failed to load startup scene: {}", scene_path);
        }

        // the entities hold what they use
        tau::assets::collect();
    }

    world.begin_play();

    tau::engine::run();

    // TAU_ON_STOP with the engine still whole
    world.end_play();

    // while the world and game library jobs may use are alive
    tau::engine::stop_jobs();

    // world and types run its code, so they go first
#ifndef TAU_STATIC_LINK
    if (game_lib.handle)
    {
        tau::engine::reset_world();
        tau::reflection::shutdown();
        tau::game_library::close(game_lib);
    }
#endif

    tau::engine::shutdown();
    return 0;
}
