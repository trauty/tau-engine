#include "runner.h"
#include "tau/asset.h"
#include "tau/assets/scene.h"
#include "tau/engine.h"
#include "tau/game.h"
#include "tau/game_library.h"
#include "tau/log.h"
#include "tau/project.h"
#include "tau/reflection.h"
#include "tau/render/classes.h"
#include "tau/render/geometry.h"
#include "tau/rhi/pipelines.h"
#include "tau/serialization.h"
#include "tau/world.h"

#include <SDL3/SDL_main.h>
#include <chrono>

// tau-runtime's sequence for a project with a game library, plus the runner's hooks
int main(int argc, char* argv[])
{
    tau::project_t project;
    tau::runner::options_t options;
    if (argc < 2 || !tau::project_t::load(argv[1], project) || !tau::runner::parse(argc, argv, 2, options))
    {
        TAU_LOG_FATAL(
            "RUNNER",
            "Usage: tau-runner <project> [--scene=PATH] [--camera=NAME] [--walk=CAMERA,SECONDS] [--size=WxH] "
            "[--frames=N] [--fps=HZ] [--stability=N [--warmup=N] [--noise-dump=FILE] [--noise-ref=FILE] [--turn-ref]] "
            "[--seed=N] [--auto-move=M_PER_S] [--auto-turn=RAD_PER_S] [--camera-fps=HZ] [--history-rate=HZ] "
            "[--dump-hdr=PREFIX] [--dump-ldr=PREFIX] [--dump-rayhit=PREFIX] [--exposure-mult=X] [--display-gain=X] "
            "[--smaa-input=FILE] [--taa-accumulate[=FRAMES]] "
            "[--gbuffer-from=PREFIX] [--probe-query=X,Y,Z] [--irr-volume=CX,CY,CZ,SX,SY,SZ[,NX,NY,NZ]] "
            "[--refl-probe=CX,CY,CZ,SX,SY,SZ[,PX,PY,PZ]] "
            "[--view=shaded|distance|normal|instance|albedo|roughness|metallic|emission|shading_normal] "
            "[--timings] [--memory-table] [--preset=NAME] [--set PATH=VALUE] "
            "[--quit-after=SECONDS] [--anim-time=SECONDS] [--churn=N] [--movers=M[,AMPLITUDE]] [--animate-lights] "
            "[--headless] "
            "[--validation] [--renderdoc] [--capture-frame=N]");
        return -1;
    }

    const tau::engine::engine_config_t engine_config = {
        .name = project.project_name,
        .validation = options.validation || tau::engine::DEBUG_BUILD,
        .headless = options.headless,
        .renderdoc = options.renderdoc,
        .settings = options.settings,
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
    // the project's class passes
    tau::renderer::classes::load();
    tau::renderer::pipelines::build_all();
    tau::renderer::pipelines::freeze();

    tau::world_t& world = tau::engine::get_active_world();

    tau::game_library_t game_lib;
    if (!tau::game_library::open(project.lib_path.string(), game_lib))
    {
        tau::engine::shutdown();
        return -1;
    }

    // game types first, else its components are dropped
    tau::reflection::run_registrations(*world.reflection_ctx);

    const std::string scene_path =
        tau::project::scene_path(options.scene.empty() ? project.startup_scene : options.scene);
    const auto load_start = std::chrono::steady_clock::now();
    const tau::scene_t* scene = tau::assets::get(tau::assets::load<tau::scene_t>(scene_path));
    if (scene) { tau::serialization::instantiate_scene(world, *scene); }
    // captures and timings start from the complete scene
    if (!tau::assets::wait_all(600000)) { TAU_LOG_ERROR("RUNNER", "Loads still in flight after 10 minutes"); }
    TAU_LOG_INFO("RUNNER", "Scene loaded in {:.1f} ms",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count());
    tau::assets::collect();
    tau::renderer::geometry::log_stats();

    const bool ready = scene && (options.camera.empty() || tau::runner::select_camera(world, options.camera));
    if (!scene) { TAU_LOG_ERROR("RUNNER", "Failed to load scene: {}", scene_path); }

    if (ready)
    {
        tau::game::run_hooks(tau::game::hook_e::LOAD, world);
        world.begin_play();

        tau::runner::start(options);
        tau::engine::run();
        tau::runner::stop();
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
