#include "imgui/imgui.h"
#include "imgui/imgui_impl_sdl3.h"
#include "imgui_backend.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/curve_edit.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/effect_edit.h"
#include "tau-editor/effect_preview.h"
#include "tau-editor/events.h"
#include "tau-editor/fog_edit.h"
#include "tau-editor/game_code.h"
#include "tau-editor/gizmos.h"
#include "tau-editor/graphics_settings.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/logo.h"
#include "tau-editor/material_edit.h"
#include "tau-editor/mixer_edit.h"
#include "tau-editor/outline_feed.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/panels/console.h"
#include "tau-editor/panels/hierarchy.h"
#include "tau-editor/panels/history_panel.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/panels/particle_graph.h"
#include "tau-editor/panels/title_bar.h"
#include "tau-editor/panels/ui_document.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/picking.h"
#include "tau-editor/placing.h"
#include "tau-editor/play_mode.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/preview.h"
#include "tau-editor/profiler.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/project_open.h"
#include "tau-editor/project_settings.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/scene_io.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/settings.h"
#include "tau-editor/sound_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/thumbnails.h"
#include "tau-editor/ui_edit.h"
#include "tau-editor/watch.h"
#include "tau/asset.h"
#include "tau/engine.h"
#include "tau/input.h"
#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/renderdoc.h"
#include "tau/rhi/vulkan.h"
#include "tau/vfs.h"
#include "tau/window.h"
#include "tau/world.h"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <filesystem>
#include <string>

static bool process_editor_event(const SDL_Event& event, tau::editor_context_t& ctx)
{
    ImGui_ImplSDL3_ProcessEvent(&event);
    tau::editor::editor_camera::process(event);
    ImGuiIO& io = ImGui::GetIO();

    // window close asks when unsaved, signal quit does not
    // a floating panel's close is imgui's
    if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && SDL_GetWindowFromEvent(&event) == tau::window::handle())
    {
        tau::editor::commands::push(tau::editor::commands::command_e::QUIT);
        return true;
    }

    if (ctx.mode == tau::editor_mode_e::EDIT) { return false; }

    namespace scene_view = tau::editor::scene_view;
    const bool mouse = event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                       event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_WHEEL;
    const bool keyboard =
        event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP || event.type == SDL_EVENT_TEXT_INPUT;
    const bool pad = event.type >= SDL_EVENT_GAMEPAD_AXIS_MOTION && event.type <= SDL_EVENT_GAMEPAD_BUTTON_UP;

    if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST && SDL_GetWindowFromEvent(&event) == tau::window::handle())
    {
        scene_view::set_game_focus(false);
    }
    // a click in the game view gives the game the input, one outside takes it back: neither is the game's
    if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !tau::input::detail::locked())
    {
        const bool in_view = scene_view::get().hovered && scene_view::tab() == scene_view::tab_e::GAME;
        if (in_view != scene_view::game_focused())
        {
            scene_view::set_game_focus(in_view);
            return true;
        }
    }
    if (!scene_view::game_focused()) { return mouse || keyboard || pad; }
    // a held pointer is the game's alone (ImGui is kept off it)
    if (mouse && tau::input::detail::locked()) { return false; }

    // the game view is an ImGui window too: over it the mouse is the game's (last frame's hover)
    const bool ignore_mouse = mouse && io.WantCaptureMouse && !scene_view::get().hovered;
    const bool ignore_keyboard = keyboard && io.WantCaptureKeyboard;
    return ignore_mouse || ignore_keyboard;
}

static ImGuiID default_dock_layout()
{
    // bump to override layouts saved in imgui.ini
    const ImGuiID dockspace_id = ImGui::GetID("MainDockSpace_v7");
    if (ImGui::DockBuilderGetNode(dockspace_id) != nullptr) { return dockspace_id; }

    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace_id, ImGui::GetMainViewport()->Size);

    ImGuiID dock_main = dockspace_id;

    constexpr f32 side_ratio = 0.22f;

    // before the bottom split so it spans full height
    ImGuiID dock_inspector = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Right, side_ratio, nullptr, &dock_main);
    ImGuiID dock_bottom = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Down, 0.28f, nullptr, &dock_main);
    // ratio of the width left after the inspector
    ImGuiID dock_hierarchy =
        ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Left, side_ratio / (1.0f - side_ratio), nullptr, &dock_main);

    ImGuiID dock_viewport = dock_main;

    ImGui::DockBuilderDockWindow("Scene Viewport", dock_viewport);
    ImGui::DockBuilderDockWindow("Game Viewport", dock_viewport);
    ImGui::DockBuilderDockWindow("Hierarchy", dock_hierarchy);
    ImGui::DockBuilderDockWindow("History", dock_hierarchy);
    ImGui::DockBuilderDockWindow("Inspector", dock_inspector);
    ImGui::DockBuilderDockWindow("Assets", dock_bottom);
    ImGui::DockBuilderDockWindow("Console", dock_bottom);

    // the scene and the hierarchy in front
    ImGui::DockBuilderGetNode(dock_viewport)->SelectedTabId = ImHashStr("#TAB", 4, ImHashStr("Scene Viewport"));
    ImGui::DockBuilderGetNode(dock_hierarchy)->SelectedTabId = ImHashStr("#TAB", 4, ImHashStr("Hierarchy"));
    ImGui::DockBuilderGetNode(dock_bottom)->SelectedTabId = ImHashStr("#TAB", 4, ImHashStr("Assets"));

    ImGui::DockBuilderFinish(dockspace_id);

    return dockspace_id;
}

// XWayland reports zero-size monitors while every monitor is off, and ImGui asserts on them
static void new_imgui_frame()
{
    ImGui_ImplSDL3_NewFrame();

    ImVector<ImGuiPlatformMonitor>& monitors = ImGui::GetPlatformIO().Monitors;
    for (i32 i = monitors.Size - 1; i >= 0; i--)
    {
        if (monitors[i].MainSize.x <= 0.0f || monitors[i].MainSize.y <= 0.0f) { monitors.erase(monitors.Data + i); }
    }

    // none left: one the main window's size
    if (monitors.empty())
    {
        int x = 0, y = 0, w = 0, h = 0;
        SDL_GetWindowPosition(tau::window::handle(), &x, &y);
        SDL_GetWindowSize(tau::window::handle(), &w, &h);

        ImGuiPlatformMonitor monitor;
        monitor.MainPos = monitor.WorkPos = ImVec2(static_cast<float>(x), static_cast<float>(y));
        monitor.MainSize = monitor.WorkSize =
            ImVec2(static_cast<float>(std::max(w, 1)), static_cast<float>(std::max(h, 1)));
        monitors.push_back(monitor);
    }

    ImGui::NewFrame();
}

static void update_editor_ui(tau::editor_context_t& ctx)
{
    tau::editor::theme::update();
    tau::editor::icons::update();
    tau::editor::logo::update();

    // opening replaces the world: before anything holds it
    tau::editor::project_open::update(ctx);

    if (!ctx.project.loaded)
    {
        tau::editor::commands::run_pending(tau::engine::get_active_world(), ctx);

        new_imgui_frame();
        tau::editor::panels::draw_title_bar(ctx);
        tau::editor::project_open::draw_gate(ctx);
        ImGui::Render();
        tau::editor::panels::publish_title_bar();
        tau::editor::imgui::submit(ImGui::GetDrawData());

        tau::editor::scene_view::submit();
        return;
    }

    // the open project holds still while another one builds and cooks
    if (!tau::editor::project_open::busy()) { tau::editor::game_code::update(ctx); }

    // after a reload, which replaces the world
    tau::world_t& world = tau::engine::get_active_world();

    tau::editor::picking::update(world, ctx);
    tau::editor::commands::run_pending(world, ctx);
    tau::editor::panels::update_asset_browser(world, ctx);

    if (!tau::editor::project_open::busy()) { tau::editor::asset_watch::tick(); }

    new_imgui_frame();

    static const ImGuiID dockspace_id = default_dock_layout();
    // the gaps between the panels are the window's frame
    ImGui::PushStyleColor(ImGuiCol_WindowBg, tau::editor::theme::color_vec(tau::editor::theme::color_e::CANVAS));
    ImGui::DockSpaceOverViewport(dockspace_id, ImGui::GetMainViewport(), ImGuiDockNodeFlags_None);
    ImGui::PopStyleColor();

    tau::editor::panels::draw_title_bar(ctx);
    tau::editor::scene_view::draw(world, ctx);
    tau::editor::panels::draw_hierarchy(world, ctx);
    tau::editor::panels::draw_history(world, ctx);
    tau::editor::panels::draw_inspector(world, ctx);
    tau::editor::panels::draw_ui_document(world, ctx);
    tau::editor::panels::draw_particle_graph(world, ctx);
    // asset browser last, so it is in front
    tau::editor::panels::draw_console();
    tau::editor::panels::draw_asset_browser(world, ctx);

    tau::editor::project_settings::draw(world, ctx);
    tau::editor::graphics_settings::draw(world, ctx);
    tau::editor::profiler::draw();
    tau::editor::watch::draw(world, ctx);
    tau::editor::theme::draw_window();
    // one modal at a time: a waiting command cancels the switch, then asks
    tau::editor::project_open::draw_gate(ctx);
    if (!tau::editor::project_open::busy()) { tau::editor::commands::draw_unsaved_prompt(ctx); }

    tau::editor::sound_edit::update(world, ctx);
    tau::editor::particle_edit::update(world, ctx);
    tau::editor::placing::update(world, ctx);
    tau::editor::handles::update(world, ctx);
    tau::editor::scene_view::update(ctx);
    tau::editor::history::update(world);
    tau::editor::outline_feed::submit(world, ctx);
    // after the panels, which report their focus; before the settings, so a key captured for a binding does not
    // also fire the old one
    tau::editor::commands::poll_shortcuts(ctx);
    tau::editor::settings::draw();
    tau::editor::project_open::draw_manager();

    ImGui::Render();
    tau::editor::panels::publish_title_bar();
    tau::editor::imgui::submit(ImGui::GetDrawData());

    tau::editor::scene_view::view_t& view = tau::editor::scene_view::get();
    tau::editor::editor_camera::update(view.camera, view.hovered && tau::editor::scene_view::tab() ==
                                                                        tau::editor::scene_view::tab_e::SCENE);
    tau::editor::scene_view::submit();
    // other worlds: after the panels asked for them
    tau::editor::preview::update_live();
    tau::editor::effect_preview::update();
    tau::editor::thumbnails::update(ctx);
}

int main(int argc, char** argv)
{
    tau::log::init();

    // before anything else logs, so the console opens with the whole session
    tau::log::set_history_capacity(4096);

    // tau-editor [project] [--renderdoc] [engine::args_usage()]
    std::filesystem::path startup_project;
    bool have_startup_project = false;
    bool load_renderdoc = false;
    tau::engine::args_t engine_args;
    for (i32 i = 1; i < argc; i++)
    {
        const std::string_view arg = argv[i];
        if (arg == "--renderdoc")
        {
            load_renderdoc = true;
            continue;
        }
        if (tau::engine::take_arg(argc, argv, i, engine_args)) { continue; }

        std::string resolved;
        have_startup_project = tau::editor::project_manager::resolve_project_arg(argv[i], resolved);
        if (have_startup_project) { startup_project = resolved; }
        else
        {
            TAU_LOG_ERROR("EDITOR", "No single .tauproject found at '{}'", argv[i]);
        }
    }

    // the prefab operations read prefab sources
    tau::assets::set_keep_sources(true);

    // the editor keeps its state in its own engine folder
    const std::string user_dir = tau::editor::project_manager::user_dir();
    tau::vfs::mount("host://", user_dir);

    if (!tau::engine::init({.name = "tau-editor",
                            .custom_title_bar = !tau::editor::settings::system_title_bar(),
                            .renderdoc = load_renderdoc,
                            .args = engine_args,
                            .log_level = tau::log::level_e::LOG_DEBUG}))
    {
        return -1;
    }

    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");

    volkInitialize();
    volkLoadInstance(tau::renderer::ctx.instance);
    volkLoadDevice(tau::renderer::ctx.device);

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    static const std::string ini_file = user_dir + "imgui.ini";
    io.IniFilename = ini_file.c_str();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    // arrows, Space and Enter in the panels; the keyboard stays the game's in Play (WantCaptureKeyboard only for text)
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigNavCaptureKeyboard = false;
    tau::editor::theme::init();
    tau::editor::icons::init();
    tau::editor::logo::init();
    ImGui_ImplSDL3_InitForVulkan(tau::window::handle());
    // pads are the game's
    ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_Manual, nullptr, 0);
    tau::editor::imgui::init();

    static tau::editor_context_t editor_ctx;
    tau::editor::handles::init(editor_ctx);
    tau::editor::placing::init(editor_ctx);
    tau::editor::gizmos::init(editor_ctx);
    tau::editor::scene_view::init();
    tau::editor::scene_edit::init(editor_ctx);
    tau::editor::panels::init_hierarchy(editor_ctx);
    tau::editor::picking::init();
    tau::editor::editor_camera::init();
    tau::editor::history::init(editor_ctx);
    tau::editor::asset_editors::register_builtin(editor_ctx);
    tau::editor::preview::init();
    tau::editor::thumbnails::init(editor_ctx);
    tau::editor::material_edit::init(editor_ctx);
    tau::editor::data_edit::init(editor_ctx);
    tau::editor::import_edit::init(editor_ctx);
    tau::editor::sound_edit::init(editor_ctx);
    tau::editor::curve_edit::init();
    tau::editor::particle_edit::init(editor_ctx);
    tau::editor::fog_edit::init(editor_ctx);
    tau::editor::mixer_edit::init(editor_ctx);
    tau::editor::ui_edit::init(editor_ctx);
    tau::editor::panels::init_ui_document();
    tau::editor::effect_edit::init();
    tau::editor::effect_preview::init();
    tau::editor::panels::init_particle_graph();
    tau::editor::asset_files::init(editor_ctx);
    tau::editor::panels::init_asset_browser(editor_ctx);
    tau::editor::prefab_edit::init(editor_ctx);
    tau::editor::prefab_stage::init(editor_ctx);
    tau::editor::scene_io::init(editor_ctx);
    tau::editor::play_mode::init(editor_ctx);
    tau::editor::game_code::init();
    tau::editor::project_open::init(editor_ctx);
    tau::editor::project_settings::init();
    tau::editor::graphics_settings::init();
    tau::editor::profiler::init();
    tau::editor::watch::init();
    tau::editor::panels::init_title_bar();
    tau::editor::settings::init();
    tau::editor::commands::set(
        tau::editor::commands::command_e::CAPTURE_GPU_FRAME,
        {.id = "capture_gpu_frame",
         .label = "Capture GPU Frame",
         .enabled = [](const tau::editor_context_t&) { return tau::renderer::renderdoc::active(); },
         .run = [](tau::world_t&, tau::editor_context_t&, const tau::editor::commands::request_t&)
         { tau::renderer::renderdoc::capture_next_frame(); }});
    tau::editor::commands::set(tau::editor::commands::command_e::QUIT,
                               {.id = "quit",
                                .label = "Quit",
                                .discards = tau::editor::commands::discards_e::EVERYTHING,
                                .run = [](tau::world_t&, tau::editor_context_t&,
                                          const tau::editor::commands::request_t&) { tau::engine::exit(); }});
    tau::editor::settings::load();

    if (have_startup_project) { tau::editor::project_open::request(startup_project, editor_ctx); }

    tau::engine::set_event_callback([&](const SDL_Event& event) { return process_editor_event(event, editor_ctx); });

    tau::engine::set_ui_callback([&]() { update_editor_ui(editor_ctx); });

    tau::engine::set_quit_callback([] { tau::editor::commands::push(tau::editor::commands::command_e::STOP); });

    tau::engine::set_post_render_callback(
        []()
        {
            ImGuiIO& io = ImGui::GetIO();
            if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
            {
                ImGui::UpdatePlatformWindows();
                ImGui::RenderPlatformWindowsDefault(nullptr, nullptr);
            }
        });

    tau::engine::run();

    // TAU_ON_STOP with the engine still whole
    if (tau::engine::get_active_world().simulating()) { tau::engine::get_active_world().end_play(); }

    // background work before what it uses: cooks, builds, loads, jobs
    tau::editor::asset_watch::stop();
    tau::editor::project_open::shutdown();
    tau::editor::game_code::shutdown();
    tau::engine::stop_jobs();

    vkDeviceWaitIdle(tau::renderer::ctx.device);

    tau::editor::events::emit(tau::editor::events::event_e::TYPES_UNLOADING, tau::engine::get_active_world(),
                              editor_ctx);
    tau::editor::thumbnails::shutdown();
    tau::editor::effect_preview::shutdown();
    tau::editor::preview::shutdown();
    tau::editor::imgui::shutdown();
    tau::editor::logo::shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    tau::engine::shutdown();

    // the current library and any that could not be released are left to the process exit

    return 0;
}
