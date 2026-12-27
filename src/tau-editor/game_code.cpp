#include "game_code.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/handles.h"
#include "tau-editor/placing.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/scene_io.h"
#include "tau-editor/toolchain.h"
#include "tau/engine.h"
#include "tau/game_library.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/project.h"
#include "tau/reflection.h"
#include "tau/scene_internal.h"
#include "tau/serialization.h"
#include "tau/world.h"

#include "json/json.hpp"
#include <chrono>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tau::editor::game_code
{
    namespace
    {
        namespace fs = std::filesystem;

        library_t g_lib;
        // reflection::keys_hash() at the last unknown-key report
        u64 g_reported_keys = 0;

        // newest build (Recompile or open gate), and the Recompile's
        build_t g_build;
        build_t g_recompile;

        // a rebuilt library waits for Edit, unless replay on reload stops Play for it and starts it again
        bool g_reload_pending = false;
        bool g_replay_on_reload = false;
        // a rebuild stopped Play to reload, so Play starts again after it
        bool g_replay_after_reload = false;

        // the Recompile's
        bool g_building = false;
        bool g_cancelling = false;
        // the last Recompile failed (not cancelled), until the next one starts
        bool g_build_failed = false;
        // a Recompile found no toolchain, until the gate takes it
        bool g_toolchain_request = false;

        // the engine folder's own xmake (scripts/tau toolchain fetch), else the one on PATH
        std::string xmake_program(const std::string& engine_dir)
        {
#if defined(_WIN32)
            const fs::path local = fs::path(engine_dir) / "toolchain" / "windows" / "xmake" / "xmake.exe";
#else
            const fs::path local = fs::path(engine_dir) / "toolchain" / "linux" / "xmake" / "xmake";
#endif
            std::error_code ec;
            return fs::is_regular_file(local, ec) ? local.string() : std::string("xmake");
        }

        // runs xmake from the project's own directory
        bool run_xmake(const std::string& project_dir, const std::string& engine_dir,
                       const std::vector<std::string>& args, const char* what, os::process_cancel_t& cancel)
        {
            auto forward = [](std::string_view raw)
            {
                const std::string line = log::strip_ansi(raw);
                if (line.empty()) { return; }

                auto has = [&line](const char* marker) { return line.find(marker) != std::string::npos; };
                if (has("error:") || has(": error")) { TAU_LOG_ERROR("BUILD", "{}", line); }
                else if (has("warning:") || has(": warning")) { TAU_LOG_WARN("BUILD", "{}", line); }
                else
                {
                    TAU_LOG_INFO("BUILD", "{}", line);
                }
            };

            const os::process_result_t run =
                os::run_process(xmake_program(engine_dir), args, project_dir, forward, &cancel);
            if (!run.started)
            {
                TAU_LOG_ERROR("EDITOR",
                              "Could not start xmake to {} the project: none on PATH, and none fetched into the "
                              "engine's toolchain/ (scripts/tau toolchain fetch). {}",
                              what, run.output);
                return false;
            }

            if (run.cancelled)
            {
                TAU_LOG_WARN("EDITOR", "Cancelled: xmake {} stopped", what);
                return false;
            }

            if (run.exit_code != 0)
            {
                TAU_LOG_ERROR("EDITOR", "xmake could not {} the project (exit {})", what, run.exit_code);
                return false;
            }
            return true;
        }

        build_result_e build_project(const fs::path& project_file, const std::string& engine_dir,
                                     os::process_cancel_t& cancel)
        {
            project_t project;
            if (!project_t::load(project_file, project))
            {
                TAU_LOG_ERROR("EDITOR", "Failed to load project for build: {}", project_file.string());
                return build_result_e::FAILED;
            }
            const std::string proj = project.project_dir.string();

#ifndef TAU_EDITOR_MODE
    #define TAU_EDITOR_MODE "debug"
#endif
            const std::string mode = TAU_EDITOR_MODE;

            if (engine_dir.empty())
            {
                TAU_LOG_ERROR("EDITOR", "Could not find this editor's engine folder to configure the project with");
                return build_result_e::FAILED;
            }

            // the engine's own toolchain, when it records one: the editor offers its download
            const toolchain::state_e tools = toolchain::query();
            if (tools == toolchain::state_e::MISSING || tools == toolchain::state_e::OUTDATED)
            {
                TAU_LOG_WARN("EDITOR", "This engine builds games with its own toolchain, which is {}",
                             tools == toolchain::state_e::MISSING ? "not downloaded yet" : "out of date");
                return build_result_e::NO_TOOLCHAIN;
            }

            // records this editor's engine in the project, so terminal and IDE builds use it too
            TAU_LOG_INFO("EDITOR", "Configuring project in {}", proj);
            if (!run_xmake(proj, engine_dir, {"f", "-P", ".", "-y", "-m", mode, "--tau_engine_dir=" + engine_dir},
                           "configure", cancel))
            {
                return build_result_e::FAILED;
            }

            // the whole project: tau.game names the library after the project, whatever the target is called
            TAU_LOG_INFO("EDITOR", "Building {}", project.project_name);
            if (!run_xmake(proj, engine_dir, {"build", "-P", "."}, "build", cancel)) { return build_result_e::FAILED; }

            TAU_LOG_INFO("EDITOR", "Project built successfully");
            return build_result_e::OK;
        }

        bool open_copy(const fs::path& source, const fs::path& trigger, library_t& out)
        {
            out = {.source = source, .trigger = trigger};
            std::error_code trigger_ec;
            out.trigger_time = fs::last_write_time(trigger, trigger_ec);

            static i32 reload_counter = 0;
            out.copy = source.parent_path() / (source.stem().string() + "-loaded-" + std::to_string(reload_counter++) +
                                               source.extension().string());

            std::error_code ec;
            fs::copy_file(source, out.copy, fs::copy_options::overwrite_existing, ec);
            if (ec)
            {
                TAU_LOG_WARN("EDITOR", "Could not copy game logic lib '{}': {}", source.string(), ec.message());
                return false;
            }

            if (!game_library::open(out.copy.string(), out.lib))
            {
                fs::remove(out.copy, ec);
                return false;
            }
            return true;
        }

        // its world destroyed and reflection reset before this
        void release()
        {
            game_library::close(g_lib.lib);
            // Windows: a retired library's copy goes at the next load's sweep
            std::error_code ec;
            fs::remove(g_lib.copy, ec);
            g_lib.lib = {};
            g_lib.copy.clear();
        }

        // the active world must be new: the library's types, then the scene; reload: the files are reported again only
        // when a saved key changed meaning (they can name no new unknown key otherwise)
        void run(editor_context_t& ctx, const library_t& lib, const nlohmann::json* scene, bool reload)
        {
            g_lib = lib;

            world_t& world = engine::get_active_world();
            reflection::build();

            if (scene) { serialization::deserialize_scene(world, *scene); }

            const u64 keys = reflection::keys_hash();
            if (!reload || keys != g_reported_keys) { scene_io::report_unknown_keys(ctx); }
            g_reported_keys = keys;
        }

        // in Edit only: a reload keeps what saving the scene keeps
        void reload(editor_context_t& ctx)
        {
            TAU_LOG_INFO("EDITOR", "Build system signaled completion. Attempting hot reload...");

            library_t lib;
            if (!open_copy(g_lib.source, g_lib.trigger, lib))
            {
                // not retried until the next build
                g_lib.trigger_time = lib.trigger_time;
                TAU_LOG_ERROR("EDITOR", "Kept the previous game code, the rebuilt library could not be loaded");
                return;
            }

            world_t& old_world = engine::get_active_world();
            const nlohmann::json scene = serialization::serialize_scene(old_world);
            const std::string scene_path(scene::path(old_world, scene::active(old_world)));
            events::emit(events::event_e::TYPES_UNLOADING, old_world, ctx);

            // the fresh world takes the render scene over: slots kept, matched by guid
            engine::reset_world(true);
            reflection::shutdown();
            release();

            run(ctx, lib, &scene, true);
            world_t& world = engine::get_active_world();
            scene::detail::set_path(world, scene::active(world), scene_path);
            events::emit(events::event_e::WORLD_REPLACED, engine::get_active_world(), ctx);

            TAU_LOG_INFO("EDITOR", "Successfully hot-reloaded game lib");
        }
    } // namespace

    void init()
    {
        using commands::command_e;
        using commands::request_t;

        commands::set(command_e::RECOMPILE, {.id = "recompile",
                                             .label = "Recompile",
                                             .icon = "recompile",
                                             .keys = {ImGuiMod_Ctrl | ImGuiKey_B},
                                             .enabled = [](const editor_context_t& ctx)
                                             { return ctx.project.loaded && !g_building && !toolchain::fetching(); },
                                             .run =
                                                 [](world_t&, editor_context_t& ctx, const request_t&)
                                             {
                                                 g_building = true;
                                                 g_cancelling = false;
                                                 g_build_failed = false;
                                                 g_recompile = start_build(ctx.project.file);
                                             }});
        commands::set(command_e::CANCEL_BUILD,
                      {.id = "cancel_build",
                       .label = "Cancel Build",
                       .icon = "cancel_build",
                       .enabled = [](const editor_context_t&) { return g_building && !g_cancelling; },
                       .run =
                           [](world_t&, editor_context_t&, const request_t&)
                       {
                           g_cancelling = true;
                           cancel_build(g_recompile);
                       }});
        commands::set(
            command_e::REPLAY_ON_RELOAD,
            {.id = "replay_on_reload",
             .label = "Replay on reload",
             .icon = "replay_on_reload",
             .checked = [](const editor_context_t&, u32) { return g_replay_on_reload; },
             .run = [](world_t&, editor_context_t&, const request_t&) { g_replay_on_reload = !g_replay_on_reload; }});
    }

    bool building() { return g_building; }

    bool cancelling() { return g_cancelling; }

    bool build_failed() { return g_build_failed; }

    bool reload_pending() { return g_reload_pending; }

    bool take_toolchain_request() { return std::exchange(g_toolchain_request, false); }

    build_t start_build(const std::filesystem::path& project_file)
    {
        // one xmake per project folder
        if (g_build.done.valid() && !build_finished(g_build))
        {
            TAU_LOG_INFO("EDITOR", "Cancelling the running build first");
            cancel_build(g_build);
            g_build.done.wait();
        }

        const std::shared_ptr<os::process_cancel_t> cancel = std::make_shared<os::process_cancel_t>();
        const std::string engine_dir = project_manager::engine_layout().root.string();
        g_build = {std::async(std::launch::async, [project_file, engine_dir, cancel]
                              { return build_project(project_file, engine_dir, *cancel); })
                       .share(),
                   cancel};
        return g_build;
    }

    bool build_finished(const build_t& build)
    { return build.done.valid() && build.done.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

    void cancel_build(const build_t& build)
    {
        if (build.cancel) { build.cancel->cancel(); }
    }

    bool build_cancelled(const build_t& build) { return build.cancel && build.cancel->requested.load(); }

    void shutdown()
    {
        if (!g_build.done.valid() || build_finished(g_build)) { return; }

        cancel_build(g_build);
        g_build.done.wait();
    }

    void unload(editor_context_t& ctx)
    {
        events::emit(events::event_e::TYPES_UNLOADING, engine::get_active_world(), ctx);
        engine::reset_world();
        if (g_lib.lib.handle)
        {
            reflection::shutdown();
            release();
        }
        g_reload_pending = false;
        g_replay_after_reload = false;
    }

    bool open_library(const project_t& project, library_t& out)
    {
        // copies of earlier loads, not the running one; Windows keeps any still mapped
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(project.lib_path.parent_path(), ec))
        {
            const fs::path path = entry.path();
            if (path.string().find("-loaded-") != std::string::npos && path != g_lib.copy) { fs::remove(path, ec); }
        }

        if (!open_copy(project.lib_path, project.trigger_path, out))
        {
            TAU_LOG_ERROR("EDITOR", "Could not load the game lib (check the build output for errors)");
            return false;
        }
        return true;
    }

    void start(editor_context_t& ctx, const library_t& library)
    {
        run(ctx, library, nullptr, false);
        TAU_LOG_INFO("EDITOR", "Successfully loaded game lib");
    }

    void update(editor_context_t& ctx)
    {
        game_library::free_retired();

        static std::chrono::steady_clock::time_point last_check = std::chrono::steady_clock::now();
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();

        if (now - last_check > std::chrono::milliseconds(250))
        {
            last_check = now;

            std::error_code ec;
            const fs::file_time_type trigger_time = fs::last_write_time(g_lib.trigger, ec);

            if (!ec && trigger_time > g_lib.trigger_time && !g_reload_pending)
            {
                g_reload_pending = true;
                if (ctx.mode != editor_mode_e::EDIT && !g_replay_on_reload)
                {
                    TAU_LOG_INFO("EDITOR", "Game library rebuilt, it reloads when Play stops");
                }
            }
        }

        // a handle drag and a stroke of stamps hold entity ids of this world: the reload waits for their release
        if (g_reload_pending && g_lib.lib.handle && !handles::dragging() && !placing::active())
        {
            if (ctx.mode == editor_mode_e::EDIT)
            {
                g_reload_pending = false;
                reload(ctx);

                if (g_replay_after_reload)
                {
                    g_replay_after_reload = false;
                    commands::push(commands::command_e::PLAY);
                }
            }
            else if (g_replay_on_reload && !g_replay_after_reload)
            {
                g_replay_after_reload = true;
                commands::push(commands::command_e::STOP);
            }
        }

        if (g_building && build_finished(g_recompile))
        {
            const build_result_e result = g_recompile.done.get();
            g_building = false;
            if (build_cancelled(g_recompile)) { TAU_LOG_WARN("EDITOR", "Recompile cancelled"); }
            else if (result == build_result_e::NO_TOOLCHAIN) { g_toolchain_request = true; }
            else if (result == build_result_e::FAILED)
            {
                TAU_LOG_ERROR("EDITOR", "Recompile failed, see console output");
                g_build_failed = true;
            }
            g_cancelling = false;
        }
    }
} // namespace tau::editor::game_code
