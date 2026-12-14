#include "imgui/imgui.h"
#include "imgui/imgui_impl_sdl3.h"
#include "imgui_backend.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/decal_gizmos.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/game_code.h"
#include "tau-editor/graphics_settings.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/light_gizmos.h"
#include "tau-editor/material_edit.h"
#include "tau-editor/outline_feed.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/panels/console.h"
#include "tau-editor/panels/hierarchy.h"
#include "tau-editor/panels/history_panel.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/panels/main_menu_bar.h"
#include "tau-editor/panels/toolbar.h"
#include "tau-editor/picking.h"
#include "tau-editor/play_mode.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/preview.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/project_open.h"
#include "tau-editor/project_settings.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/scene_io.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/settings.h"
#include "tau-editor/thumbnails.h"
#include "tau-editor/volume_gizmos.h"
#include "tau/asset.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/physics/physics.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/rhi/renderdoc.h"
#include "tau/rhi/vulkan.h"
#include "tau/systems/guid.h"
#include "tau/vfs.h"
#include "tau/window.h"
#include "tau/world.h"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

using tau::operator""_h;

static bool process_editor_event(const SDL_Event& event, tau::editor_context_t& ctx)
{
    ImGui_ImplSDL3_ProcessEvent(&event);
    ImGuiIO& io = ImGui::GetIO();

    // window close asks when unsaved, signal quit does not
    // a floating panel's close is imgui's
    if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && SDL_GetWindowFromEvent(&event) == tau::window::get_window())
    {
        tau::editor::commands::push(tau::editor::commands::command_e::QUIT);
        return true;
    }

    if (ctx.mode == tau::editor_mode_e::EDIT) { return false; }

    // the game view is an ImGui window too: over it the mouse is the game's (last frame's hover)
    bool ignore_mouse = io.WantCaptureMouse && !tau::editor::scene_view::get().hovered &&
                        (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                         event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_WHEEL);

    bool ignore_keyboard =
        io.WantCaptureKeyboard &&
        (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP || event.type == SDL_EVENT_TEXT_INPUT);

    return ignore_mouse || ignore_keyboard;
}

static void update_window_title(const tau::editor_context_t& ctx)
{
    static std::string current;

    std::string scene =
        ctx.scene_path.empty() ? std::string("Untitled") : std::filesystem::path(ctx.scene_path).filename().string();
    if (tau::editor::prefab_stage::is_open())
    {
        scene = std::filesystem::path(tau::assets::path_of(tau::editor::prefab_stage::prefab())).filename().string() +
                " in " + scene;
    }
    const std::string title = scene + (tau::editor::history::any_dirty() ? "*" : "") + " - tau editor";
    if (title == current) { return; }

    current = title;
    SDL_SetWindowTitle(tau::window::get_window(), title.c_str());
}

static ImGuiID default_dock_layout()
{
    // bump to override layouts saved in imgui.ini
    const ImGuiID dockspace_id = ImGui::GetID("MainDockSpace_v6");
    if (ImGui::DockBuilderGetNode(dockspace_id) != nullptr) { return dockspace_id; }

    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace_id, ImGui::GetMainViewport()->Size);

    f32 view_h = ImGui::GetMainViewport()->Size.y;

    ImGuiID dock_main = dockspace_id;

    ImGuiID dock_toolbar = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Up, 32.0f / view_h, nullptr, &dock_main);
    constexpr f32 side_ratio = 0.22f;

    // before the bottom split so it spans full height
    ImGuiID dock_inspector = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Right, side_ratio, nullptr, &dock_main);
    ImGuiID dock_bottom = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Down, 0.28f, nullptr, &dock_main);
    // ratio of the width left after the inspector
    ImGuiID dock_hierarchy =
        ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Left, side_ratio / (1.0f - side_ratio), nullptr, &dock_main);

    ImGuiID dock_viewport = dock_main;

    ImGui::DockBuilderDockWindow("Toolbar", dock_toolbar);
    ImGui::DockBuilderDockWindow("Scene Viewport", dock_viewport);
    ImGui::DockBuilderDockWindow("Hierarchy", dock_hierarchy);
    ImGui::DockBuilderDockWindow("History", dock_hierarchy);
    ImGui::DockBuilderDockWindow("Inspector", dock_inspector);
    ImGui::DockBuilderDockWindow("Assets", dock_bottom);
    ImGui::DockBuilderDockWindow("Console", dock_bottom);

    // hierarchy in front
    ImGui::DockBuilderGetNode(dock_hierarchy)->SelectedTabId = ImHashStr("#TAB", 4, ImHashStr("Hierarchy"));
    ImGui::DockBuilderGetNode(dock_bottom)->SelectedTabId = ImHashStr("#TAB", 4, ImHashStr("Assets"));

    ImGui::DockBuilderFinish(dockspace_id);

    return dockspace_id;
}

// Inter for the UI, Noto Sans CJK merged in for what Inter lacks (both SIL OFL, lib/fonts); glyphs bake when first
// drawn; ImGui's own font without the files
static void load_fonts()
{
    constexpr f32 SIZE = 15.0f;
    ImGuiIO& io = ImGui::GetIO();
    const std::filesystem::path dir = tau::editor::project_manager::engine_layout().root / "lib" / "fonts";
    const std::string ui = (dir / "inter" / "Inter-Regular.ttf").string();
    const std::string cjk = (dir / "noto-cjk" / "NotoSansCJKsc-Regular.otf").string();

    std::error_code ec;
    if (!std::filesystem::is_regular_file(ui, ec) || !io.Fonts->AddFontFromFileTTF(ui.c_str(), SIZE))
    {
        TAU_LOG_WARN("EDITOR", "No UI font at {}: ImGui's own", ui);
        io.Fonts->AddFontDefaultVector();
        return;
    }
    ImFontConfig merge;
    merge.MergeMode = true;
    if (!std::filesystem::is_regular_file(cjk, ec) || !io.Fonts->AddFontFromFileTTF(cjk.c_str(), SIZE, &merge))
    {
        TAU_LOG_WARN("EDITOR", "No CJK font at {}: those characters show as '?'", cjk);
    }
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
        SDL_GetWindowPosition(tau::window::get_window(), &x, &y);
        SDL_GetWindowSize(tau::window::get_window(), &w, &h);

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
    // opening replaces the world: before anything holds it
    tau::editor::project_open::update(ctx);

    if (!ctx.project.loaded)
    {
        tau::editor::commands::run_pending(tau::engine::get_active_world(), ctx);

        new_imgui_frame();
        tau::editor::project_open::draw_gate(ctx);
        ImGui::Render();
        tau::editor::imgui::submit(ImGui::GetDrawData());

        tau::editor::scene_view::submit(ctx);
        return;
    }

    // the open project holds still while another one builds and cooks
    if (!tau::editor::project_open::busy()) { tau::editor::game_code::update(ctx); }

    // after a reload, which replaces the world
    tau::world_t& world = tau::engine::get_active_world();

    tau::editor::picking::update(world, ctx);
    tau::editor::commands::run_pending(world, ctx);
    tau::editor::panels::update_asset_browser(world, ctx);

    update_window_title(ctx);

    if (!tau::editor::project_open::busy()) { tau::editor::asset_watch::tick(); }

    new_imgui_frame();

    static const ImGuiID dockspace_id = default_dock_layout();
    ImGui::DockSpaceOverViewport(dockspace_id, ImGui::GetMainViewport(), ImGuiDockNodeFlags_None);

    tau::editor::panels::draw_main_menu_bar(world, ctx);
    tau::editor::scene_view::draw(world, ctx);
    tau::editor::panels::draw_hierarchy(world, ctx);
    tau::editor::panels::draw_history(world, ctx);
    tau::editor::panels::draw_inspector(world, ctx);
    tau::editor::panels::draw_toolbar(world, ctx);
    // asset browser last, so it is in front
    tau::editor::panels::draw_console(world, ctx);
    tau::editor::panels::draw_asset_browser(world, ctx);

    tau::editor::project_settings::draw(world, ctx);
    tau::editor::graphics_settings::draw(world, ctx);
    // one modal at a time: a waiting command cancels the switch, then asks
    tau::editor::project_open::draw_gate(ctx);
    if (!tau::editor::project_open::busy()) { tau::editor::commands::draw_unsaved_prompt(ctx); }

    tau::editor::handles::update(world, ctx);
    tau::editor::scene_view::update(ctx);
    tau::editor::history::update(world);
    tau::editor::outline_feed::submit(world, ctx);
    // after the panels, which report their focus; before the settings, so a key captured for a binding does not
    // also fire the old one
    tau::editor::commands::poll_shortcuts(ctx);
    tau::editor::settings::draw();
    tau::editor::project_open::draw_manager(ctx);

    ImGui::Render();
    tau::editor::imgui::submit(ImGui::GetDrawData());

    tau::editor::scene_view::view_t& view = tau::editor::scene_view::get();
    if (ctx.mode == tau::editor_mode_e::EDIT) { tau::editor::editor_camera::update(view.camera, view.hovered); }
    tau::editor::scene_view::submit(ctx);
    // other worlds: after the panels asked for them
    tau::editor::preview::update_live(ctx);
    tau::editor::thumbnails::update(ctx);
}

int main(int argc, char** argv)
{
    tau::log::init();

    // before anything else logs, so the console opens with the whole session
    tau::log::set_history_capacity(4096);

    // tau-editor [project] [--renderdoc] [--preset=NAME] [--set PATH=VALUE]...
    std::filesystem::path startup_project;
    bool have_startup_project = false;
    bool load_renderdoc = false;
    tau::renderer::settings::args_t graphics_args;
    for (i32 i = 1; i < argc; i++)
    {
        const std::string_view arg = argv[i];
        if (arg == "--renderdoc")
        {
            load_renderdoc = true;
            continue;
        }
        if (tau::renderer::settings::take_arg(argc, argv, i, graphics_args)) { continue; }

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
    tau::vfs::mount("user://", user_dir);

    if (!tau::engine::init({.name = "tau-editor",
                            .renderdoc = load_renderdoc,
                            .settings = graphics_args,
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
    load_fonts();
    ImGui_ImplSDL3_InitForVulkan(tau::window::get_window());
    tau::editor::imgui::init();

    static tau::editor_context_t editor_ctx;
    tau::editor::handles::init(editor_ctx);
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
    // after the transform update, before the overlay; the main view's
    tau::renderer::frame::register_producer(
        "EditorColliders"_h, tau::renderer::FEATURE_ORDER_OVERLAY - 1,
        [](tau::renderer::graph::graph_t&, const tau::renderer::frame::world_targets_t&,
           const tau::renderer::frame::view_targets_t& v, tau::ecs::registry_t& reg)
        {
            if (!v.main) { return; }
            // every one with the switch, else the selected
            if (tau::editor::scene_view::shows(tau::editor::scene_view::gizmo_e::COLLIDERS))
            {
                tau::physics::draw_colliders(reg, v.view.name_hash);
                return;
            }
            std::vector<tau::ecs::entity_t> selected;
            for (const u64 guid : editor_ctx.selection.guids)
            {
                const tau::ecs::entity_t entity = tau::guid_system::find(reg, guid);
                if (entity != tau::ecs::NULL_ENTITY) { selected.push_back(entity); }
            }
            if (!selected.empty()) { tau::physics::draw_colliders(reg, v.view.name_hash, selected); }
        });
    tau::renderer::frame::register_producer("EditorLights"_h, tau::renderer::FEATURE_ORDER_OVERLAY - 1,
                                            [](tau::renderer::graph::graph_t&,
                                               const tau::renderer::frame::world_targets_t&,
                                               const tau::renderer::frame::view_targets_t& v, tau::ecs::registry_t& reg)
                                            {
                                                if (v.main)
                                                {
                                                    tau::editor::light_gizmos::draw(reg, editor_ctx, v.view.name_hash);
                                                }
                                            });
    tau::renderer::frame::register_producer("EditorDecals"_h, tau::renderer::FEATURE_ORDER_OVERLAY - 1,
                                            [](tau::renderer::graph::graph_t&,
                                               const tau::renderer::frame::world_targets_t&,
                                               const tau::renderer::frame::view_targets_t& v, tau::ecs::registry_t& reg)
                                            {
                                                if (v.main)
                                                {
                                                    tau::editor::decal_gizmos::draw(reg, editor_ctx, v.view.name_hash);
                                                }
                                            });
    tau::renderer::frame::register_producer("EditorGiVolumes"_h, tau::renderer::FEATURE_ORDER_OVERLAY - 1,
                                            [](tau::renderer::graph::graph_t&,
                                               const tau::renderer::frame::world_targets_t&,
                                               const tau::renderer::frame::view_targets_t& v, tau::ecs::registry_t& reg)
                                            {
                                                if (v.main)
                                                {
                                                    tau::editor::volume_gizmos::draw(reg, editor_ctx, v.view.name_hash);
                                                }
                                            });
    tau::editor::settings::load();

    if (have_startup_project) { tau::editor::project_open::request(startup_project, editor_ctx); }

    tau::engine::set_event_callback([&](const SDL_Event& event) { return process_editor_event(event, editor_ctx); });

    tau::engine::set_ui_callback([&]() { update_editor_ui(editor_ctx); });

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

    // background work before what it uses: cooks, builds, loads, jobs
    tau::editor::asset_watch::stop();
    tau::editor::project_open::shutdown();
    tau::editor::game_code::shutdown();
    tau::engine::stop_jobs();

    vkDeviceWaitIdle(tau::renderer::ctx.device);

    tau::editor::events::emit(tau::editor::events::event_e::TYPES_UNLOADING, tau::engine::get_active_world(),
                              editor_ctx);
    tau::editor::thumbnails::shutdown();
    tau::editor::preview::shutdown();
    tau::editor::imgui::shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    tau::engine::shutdown();

    // the current library and any that could not be released are left to the process exit

    return 0;
}
