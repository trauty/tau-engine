#include "runner.h"
#include "tau/asset.h"
#include "tau/engine.h"
#include "tau/game_library.h"
#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/options.h"
#include "tau/particles/particles.h"
#include "tau/project.h"
#include "tau/reflection.h"
#include "tau/render/classes.h"
#include "tau/rhi/pipelines.h"
#include "tau/scene_internal.h"
#include "tau/vfs.h"
#include "tau/world.h"

#include <SDL3/SDL_main.h>
#include <chrono>
#include <filesystem>

namespace
{
    void mount_user_folder(const tau::project_t& project, const std::string& given)
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path dir = fs::absolute(given, ec);
        if (given.empty())
        {
            dir = project.cooked_assets_dir / "runner-user";
            fs::remove_all(dir, ec);
        }
        tau::vfs::mount("user://", dir.generic_string() + "/");
    }
} // namespace

// tau-runtime's sequence for a project with a game library, plus the runner's hooks
int main(int argc, char* argv[])
{
    tau::project_t project;
    tau::runner::options_t options;
    if (argc < 2 || !tau::project_t::load(argv[1], project) || !tau::runner::parse(argc, argv, 2, options))
    {
        TAU_LOG_FATAL("RUNNER", "Usage: tau-runner <project> {}", tau::runner::usage());
        return -1;
    }

    const tau::engine::engine_config_t engine_config = {
        .name = project.project_name,
        .validation = options.validation || tau::engine::DEBUG_BUILD,
        .headless = options.headless,
        .audio = false,
        .renderdoc = options.renderdoc,
        .shader_stats = options.shader_stats,
        .args = options.args,
        .log_level = tau::log::level_e::LOG_DEBUG,
    };
    if (!tau::engine::init(engine_config)) { return -1; }
    if (!tau::renderer::settings::clean())
    {
        tau::engine::shutdown();
        return -1;
    }
    // engine:// stays on the engine's own tree, mounted by engine::init()
    tau::project::mount(project);
    mount_user_folder(project, options.user_dir);
    // the project's class passes, then every kernel built once
    tau::renderer::classes::load();
    tau::nodes::load();
    tau::particles::load();
    if (!tau::renderer::pipelines::freeze())
    {
        tau::engine::shutdown();
        return -1;
    }

    tau::world_t& world = tau::engine::get_active_world();

    tau::game_library_t game_lib;
    if (!tau::game_library::open(project.lib_path.string(), game_lib))
    {
        tau::engine::shutdown();
        return -1;
    }

    // game types first, else its components are dropped
    tau::reflection::build();
    tau::options::load();

    const std::string scene_path =
        tau::project::asset_path(options.scene.empty() ? project.settings.startup_scene : options.scene);
    const auto load_start = std::chrono::steady_clock::now();
    tau::scene::load(world, scene_path);
    const bool loaded = tau::scene::detail::complete(world, 600000);
    // captures and timings start from the complete scene
    if (!tau::assets::wait_all(600000)) { TAU_LOG_ERROR("RUNNER", "Loads still in flight after 10 minutes"); }
    TAU_LOG_INFO("RUNNER", "Scene loaded in {:.1f} ms",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count());
    tau::assets::collect();

    const bool ready = loaded && (options.camera.empty() || tau::runner::select_camera(world, options.camera));
    if (!loaded) { TAU_LOG_ERROR("RUNNER", "Failed to load scene: {}", scene_path); }

    if (ready)
    {
        world.begin_play();

        tau::runner::start(options);
        tau::engine::run();
        tau::runner::stop();
        world.end_play();
    }

    // while the world and game library jobs may use are alive
    tau::engine::stop_jobs();

    // world and types run its code, so they go first
    tau::engine::reset_world();
    tau::reflection::shutdown();
    tau::game_library::close(game_lib);

    tau::engine::shutdown();
    return ready && tau::runner::succeeded() ? 0 : 1;
}
