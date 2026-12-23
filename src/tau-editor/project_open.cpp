#include "project_open.h"

#include "tau-editor/asset_cook.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/game_code.h"
#include "tau-editor/launcher.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/scene_io.h"
#include "tau-editor/toolchain.h"
#include "tau/asset.h"
#include "tau/assets/shader.h"
#include "tau/engine.h"
#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/os.h"
#include "tau/particles/particles.h"
#include "tau/project.h"
#include "tau/render/classes.h"
#include "tau/rhi/pipelines.h"
#include "tau/vfs.h"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_misc.h>
#include <chrono>
#include <future>
#include <string>
#include <vector>

namespace tau::editor::project_open
{
    namespace
    {
        namespace fs = std::filesystem;

        // build the library, cook the assets, warm the pipeline cache, then open, all but the open off the UI thread
        // an open project stays open and drawn until the new one replaces it
        enum class gate_state_e
        {
            IDLE,
            UPDATING,
            // the engine's own toolchain is missing: the prompt, then its download
            TOOLCHAIN,
            FETCHING,
            BUILDING,
            COOKING,
            WARMING,
        };

        // what a toolchain download continues with: the open's build, or a Recompile over the open project
        enum class after_fetch_e
        {
            OPEN,
            RECOMPILE,
        };

        gate_state_e g_gate = gate_state_e::IDLE;
        after_fetch_e g_after_fetch = after_fetch_e::OPEN;
        fs::path g_pending;
        std::string g_update_question;

        game_code::build_t g_build;
        // before the cook's future: its thread writes them
        std::string g_cook_error;
        asset_cook::cook_report_t g_cook_report;
        os::process_cancel_t g_cook_cancel;
        std::future<bool> g_cook;
        bool g_warm_cancelled = false;
        bool g_manager_open = false;

        bool ready(const std::future<bool>& future)
        { return future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

        bool has_game_library(const fs::path& project_file)
        {
            project_t project;
            return project_t::load(project_file, project) && fs::exists(project.lib_path);
        }

        // over an open project the manager reopens, where the status shows
        void report_failure(editor_context_t& ctx, const std::string& status)
        {
            launcher::report_status(status, true);
            if (ctx.project.loaded) { g_manager_open = true; }
        }

        void finish(editor_context_t& ctx, const std::string& status, bool failed)
        {
            g_gate = gate_state_e::IDLE;
            if (failed) { report_failure(ctx, status); }
            else
            {
                launcher::report_status(status);
            }
        }

        // before anything loads: cooked data may predate this engine (a format bump breaks materials until recooked)
        // a failure is reported and opening carries on, what still fails to load draws as the fallback
        void start_cook(const fs::path& project_file)
        {
            g_pending = project_file;
            g_gate = gate_state_e::COOKING;

            // the open project's queued saves go into it first
            asset_watch::flush();
            g_cook_cancel.reset();
            g_cook_report = {};
            g_cook =
                std::async(std::launch::async, [file = project_file.string()]
                           { return asset_cook::cook_project(file, g_cook_error, &g_cook_cancel, &g_cook_report); });
        }

        // always builds: an up to date project costs a moment, a library left from an older engine build crashes
        void start_build(const fs::path& project_file)
        {
            g_pending = project_file;
            g_gate = gate_state_e::BUILDING;
            launcher::report_status("Building " + project_file.filename().string() + "...");
            g_build = game_code::start_build(project_file);
        }

        fs::path startup_scene_source(const project_t& project)
        {
            const std::string rel = asset_files::rel_of(project::asset_path(project.settings.startup_scene));
            return rel.empty() ? fs::path{} : project.assets_dir / rel;
        }

        // false leaves the open project as it was
        bool open(const fs::path& project_file, editor_context_t& ctx)
        {
            if (!fs::exists(project_file))
            {
                TAU_LOG_ERROR("EDITOR", "Project file not found: {}", project_file.string());
                return false;
            }

            project_t project;
            if (!project_t::load(project_file, project))
            {
                TAU_LOG_ERROR("EDITOR", "Failed to load project file: {}", project_file.string());
                return false;
            }

            // the last step that can fail
            game_code::library_t library;
            if (!game_code::open_library(project, library)) { return false; }

            ctx.project.file = project_file.string();
            // shaders and game code are edited outside the editor, watching is how it hears about them
            // stopping the old watch waits for its cook, which reads the cook project
            asset_watch::start(project.assets_dir, project_manager::engine_layout().assets);
            // saving from the inspector reimports through the cooker, which needs to know the project
            asset_cook::set_project(ctx.project.file);

            // assets were brought up to date before this, see start_cook

            // engine:// stays on the editor's own cooked tree where vfs::init put it
            project::mount(project);
            vfs::mount("src://", project.assets_dir.generic_string() + "/");
            // the project's class passes
            renderer::classes::load();
            nodes::load();
            particles::load();
            particle_edit::cooked(vfs::GAME_NS, g_cook_report.graph_issues);
            renderer::pipelines::build_all();

            // the previous project's world goes while its library is loaded
            game_code::unload(ctx);

            ctx.selection.clear();
            ctx.inspected_asset.clear();
            ctx.project.dir = project.project_dir.string();
            ctx.project.assets_dir = project.assets_dir.string();
            ctx.project.cooked_dir = project.cooked_assets_dir.string();
            scene_io::set_path(ctx, {});
            events::emit(events::event_e::PROJECT_OPENED, engine::get_active_world(), ctx);
            assets::collect();

            game_code::start(ctx, library);

            if (!project.settings.startup_scene.empty())
            {
                const fs::path scene = startup_scene_source(project);
                if (!scene.empty() && fs::is_regular_file(scene))
                {
                    scene_io::load(engine::get_active_world(), ctx, scene.string());
                }
                else
                {
                    TAU_LOG_WARN("EDITOR", "Startup scene not found: {}", scene.string());
                }
            }

            project_manager::add_recent(project_file.string());
            TAU_LOG_INFO("EDITOR", "Opened project: {}", project_file.string());
            return true;
        }

        // the engine stamp check still refuses the previous library if it no longer fits
        void open_unbuilt(editor_context_t& ctx, const char* why)
        {
            if (has_game_library(g_pending))
            {
                TAU_LOG_WARN("EDITOR", "{}, opening with the previous game library", why);
                start_cook(g_pending);
            }
            else
            {
                finish(ctx, std::string(why) + ", see console output", true);
            }
        }

        void finish_build(editor_context_t& ctx)
        {
            const game_code::build_result_e result = g_build.done.get();
            if (game_code::build_cancelled(g_build)) { finish(ctx, "Build cancelled", false); }
            else if (result == game_code::build_result_e::OK) { start_cook(g_pending); }
            else if (result == game_code::build_result_e::NO_TOOLCHAIN)
            {
                g_gate = gate_state_e::TOOLCHAIN;
                g_after_fetch = after_fetch_e::OPEN;
            }
            else
            {
                open_unbuilt(ctx, "The build failed");
            }
        }

        // no download, or a failed one: the open goes on as after a failed build, a Recompile keeps the running code
        void skip_fetch(editor_context_t& ctx, bool cancelled)
        {
            if (g_after_fetch == after_fetch_e::RECOMPILE)
            {
                TAU_LOG_WARN("EDITOR", "Not recompiled: this engine's toolchain is not downloaded");
                g_gate = gate_state_e::IDLE;
            }
            else if (cancelled) { finish(ctx, "Toolchain download cancelled", false); }
            else
            {
                open_unbuilt(ctx, "Not built without the toolchain");
            }
        }

        void finish_fetch(editor_context_t& ctx)
        {
            if (!toolchain::fetch_succeeded())
            {
                skip_fetch(ctx, toolchain::fetch_cancelled());
                return;
            }
            if (g_after_fetch == after_fetch_e::OPEN)
            {
                start_build(g_pending);
                return;
            }
            g_gate = gate_state_e::IDLE;
            commands::push(commands::command_e::RECOMPILE);
        }

        // the open builds its pipelines on the UI thread: from a warm cache that is a moment, cold it froze the editor
        void start_warm(const fs::path& project_file)
        {
            g_gate = gate_state_e::WARMING;
            g_warm_cancelled = false;

            std::vector<fs::path> files;
            project_t project;
            const asset_type_t* shader_type = assets::type_by_id(get_type_id<shader_t>());
            if (project_t::load(project_file, project) && shader_type)
            {
                std::error_code ec;
                for (fs::recursive_directory_iterator it(project.cooked_assets_dir / "game", ec), end; it != end;
                     it.increment(ec))
                {
                    if (it->is_regular_file(ec) && it->path().extension() == shader_type->cooked_extension)
                    {
                        files.push_back(it->path());
                    }
                }
            }
            renderer::pipelines::warm_start(std::move(files));
        }

        void finish_cook(editor_context_t& ctx)
        {
            const bool cooked = g_cook.get();

            // a cancelled cook opens nothing, half cooked assets would only show fallbacks
            if (g_cook_cancel.requested.load())
            {
                TAU_LOG_WARN("EDITOR", "Cancelled cooking {}", g_pending.filename().string());
                finish(ctx, "Cooking cancelled", false);
                return;
            }

            if (!cooked)
            {
                TAU_LOG_ERROR("EDITOR", "Could not bring the project's cooked assets up to date: {}", g_cook_error);
            }
            start_warm(g_pending);
        }

        void finish_warm(editor_context_t& ctx)
        {
            if (g_warm_cancelled)
            {
                finish(ctx, "Opening cancelled", false);
                return;
            }

            if (!open(g_pending, ctx))
            {
                finish(ctx, "The project failed to open, see console output", true);
                return;
            }
            g_gate = gate_state_e::IDLE;
            ctx.project.loaded = true;
            launcher::report_status({});
        }

        void cancel()
        {
            switch (g_gate)
            {
            case gate_state_e::IDLE: break;
            case gate_state_e::UPDATING: g_gate = gate_state_e::IDLE; break;
            case gate_state_e::TOOLCHAIN: g_gate = gate_state_e::IDLE; break;
            case gate_state_e::FETCHING: toolchain::cancel_fetch(); break;
            case gate_state_e::BUILDING: game_code::cancel_build(g_build); break;
            case gate_state_e::COOKING: g_cook_cancel.cancel(); break;
            case gate_state_e::WARMING:
                g_warm_cancelled = true;
                renderer::pipelines::warm_cancel();
                break;
            }
        }

        void draw_building(const editor_context_t& ctx)
        {
            if (project_manager::draw_waiting("building project", "Building " + g_pending.filename().string() + " ...",
                                              game_code::build_cancelled(g_build), ctx.project.loaded))
            {
                game_code::cancel_build(g_build);
            }
        }

        void draw_updating(editor_context_t& ctx)
        {
            const auto answer = project_manager::draw_question("updating project", g_update_question, "Update and open",
                                                               "Cancel", ctx.project.loaded);
            if (answer == project_manager::answer_e::YES)
            {
                if (project_t::set_engine_version(g_pending, engine::version())) { start_build(g_pending); }
                else
                {
                    finish(ctx, "The project file could not be updated", true);
                }
            }
            else if (answer == project_manager::answer_e::NO) { finish(ctx, "Opening cancelled", false); }
        }

        void draw_toolchain(editor_context_t& ctx)
        {
            const char* license = toolchain::license_url();
            const auto answer = project_manager::draw_question("downloading the toolchain", toolchain::question(),
                                                               license ? "Accept and download" : "Download", "Not now",
                                                               ctx.project.loaded, license ? "View license" : nullptr);
            if (answer == project_manager::answer_e::YES)
            {
                toolchain::start_fetch();
                g_gate = gate_state_e::FETCHING;
            }
            else if (answer == project_manager::answer_e::NO) { skip_fetch(ctx, false); }
            else if (answer == project_manager::answer_e::OTHER && !SDL_OpenURL(license))
            {
                TAU_LOG_WARN("EDITOR", "Could not show {}: {}", license, SDL_GetError());
            }
        }

        void draw_fetching(const editor_context_t& ctx)
        {
            if (project_manager::draw_waiting("downloading the toolchain", toolchain::progress(),
                                              toolchain::fetch_cancelled(), ctx.project.loaded))
            {
                toolchain::cancel_fetch();
            }
        }

        void draw_warming(const editor_context_t& ctx)
        {
            const renderer::pipelines::warm_progress_t p = renderer::pipelines::warm_progress();
            const std::string line = "Preparing " + g_pending.filename().string() +
                                     "'s pipelines: " + std::to_string(p.done) + " / " + std::to_string(p.total);
            if (project_manager::draw_waiting("preparing pipelines", line, g_warm_cancelled, ctx.project.loaded))
            {
                cancel();
            }
        }

        void draw_cooking(const editor_context_t& ctx)
        {
            if (project_manager::draw_waiting(
                    "cooking assets", "Bringing " + g_pending.filename().string() + "'s cooked assets up to date ...",
                    g_cook_cancel.requested.load(), ctx.project.loaded))
            {
                g_cook_cancel.cancel();
            }
        }
    } // namespace

    void init(editor_context_t&)
    {
        commands::set(commands::command_e::OPEN_PROJECT,
                      {.label = "Open Project",
                       .discards = commands::discards_e::EVERYTHING,
                       .enabled = [](const editor_context_t&) { return !busy(); },
                       .run = [](world_t&, editor_context_t& ctx, const commands::request_t& request)
                       { project_open::request(request.path, ctx); }});
        commands::set(
            commands::command_e::PROJECT_MANAGER,
            {.id = "project_manager",
             .label = "Project Manager",
             .checked = [](const editor_context_t&, u32) { return g_manager_open; },
             .run = [](world_t&, editor_context_t&, const commands::request_t&) { g_manager_open = !g_manager_open; }});
    }

    // a project opens only in an editor of the engine version it is made for
    void request(const std::filesystem::path& project_file, editor_context_t& ctx)
    {
        project_t project;
        if (!project_t::load(project_file, project))
        {
            report_failure(ctx, "The project file could not be read, see console output");
            return;
        }

        const std::string engine_version = major_minor(engine::version());
        const i32 order =
            project.engine_version.empty() ? -1 : compare_major_minor(project.engine_version, engine_version);
        if (order == 0)
        {
            start_build(project_file);
            return;
        }

        if (order > 0)
        {
            TAU_LOG_ERROR("EDITOR", "{} is made for tau {}, this editor is tau {}", project_file.filename().string(),
                          project.engine_version, engine_version);
            report_failure(ctx, "The project needs a tau " + project.engine_version + " editor, this one is " +
                                    engine_version);
            return;
        }

        g_pending = project_file;
        g_gate = gate_state_e::UPDATING;
        g_update_question = project.engine_version.empty()
                                ? project_file.filename().string() + " names no engine version. Make it a tau " +
                                      engine_version + " project?"
                                : project_file.filename().string() + " is made for tau " + project.engine_version +
                                      ". Update it to tau " + engine_version +
                                      "? Its engine version changes in the project file.";
    }

    bool busy() { return g_gate != gate_state_e::IDLE; }

    void update(editor_context_t& ctx)
    {
        // a quit with unsaved work asks over the open project, once the switch has stopped
        if (ctx.project.loaded && commands::waiting()) { cancel(); }

        // a Recompile without the toolchain asks over the open project
        if (g_gate == gate_state_e::IDLE && ctx.project.loaded && game_code::take_toolchain_request())
        {
            g_gate = gate_state_e::TOOLCHAIN;
            g_after_fetch = after_fetch_e::RECOMPILE;
        }

        if (g_gate == gate_state_e::FETCHING && !toolchain::fetching()) { finish_fetch(ctx); }
        if (g_gate == gate_state_e::BUILDING && game_code::build_finished(g_build)) { finish_build(ctx); }
        if (g_gate == gate_state_e::COOKING && ready(g_cook)) { finish_cook(ctx); }
        if (g_gate == gate_state_e::WARMING && !renderer::pipelines::warm_progress().running) { finish_warm(ctx); }
    }

    void draw_gate(editor_context_t& ctx)
    {
        switch (g_gate)
        {
        case gate_state_e::BUILDING: draw_building(ctx); break;
        case gate_state_e::UPDATING: draw_updating(ctx); break;
        case gate_state_e::TOOLCHAIN: draw_toolchain(ctx); break;
        case gate_state_e::FETCHING: draw_fetching(ctx); break;
        case gate_state_e::COOKING: draw_cooking(ctx); break;
        case gate_state_e::WARMING: draw_warming(ctx); break;
        case gate_state_e::IDLE:
        {
            if (ctx.project.loaded)
            {
                project_manager::close_gate_modal();
                break;
            }

            std::string chosen;
            if (launcher::draw(chosen, nullptr)) { request(chosen, ctx); }
            break;
        }
        }
    }

    void draw_manager()
    {
        if (!g_manager_open) { return; }

        std::string chosen;
        if (launcher::draw(chosen, &g_manager_open))
        {
            g_manager_open = false;
            commands::push(commands::command_e::OPEN_PROJECT, chosen);
        }
    }

    void shutdown()
    {
        toolchain::shutdown();
        g_cook_cancel.cancel();
        if (g_cook.valid()) { g_cook.wait(); }
        renderer::pipelines::warm_cancel(true);
    }
} // namespace tau::editor::project_open
