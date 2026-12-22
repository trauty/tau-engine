#include "title_bar.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/game_code.h"
#include "tau-editor/history.h"
#include "tau-editor/logo.h"
#include "tau-editor/panels/console.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/sound_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/rhi/renderdoc.h"
#include "tau/window.h"

#include <SDL3/SDL_video.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace tau::editor::panels
{
    namespace
    {
        using commands::command_e;

        enum class button_e : u8
        {
            MINIMIZE,
            MAXIMIZE,
            CLOSE,
        };

        // this frame's bar and what takes clicks on it, in ImGui's coordinates
        ImGuiWindow* g_bar_window = nullptr;
        ImRect g_bar;
        std::vector<ImRect> g_holes;
        std::vector<window::rect_t> g_published;

        // the bar's padding makes it a title bar's height, the menus keep the style's
        ImVec2 g_menu_padding;

        bool begin_menu(const char* label)
        {
            if (!ImGui::BeginMenu(label)) { return false; }
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, g_menu_padding);
            return true;
        }

        void end_menu()
        {
            ImGui::PopStyleVar();
            ImGui::EndMenu();
        }

        std::string scene_title(const editor_context_t& ctx)
        {
            std::string scene = ctx.scene_path.empty() ? std::string("Untitled")
                                                       : std::filesystem::path(ctx.scene_path).filename().string();
            if (prefab_stage::is_open())
            {
                scene =
                    std::filesystem::path(assets::path_of(prefab_stage::prefab())).filename().string() + " in " + scene;
            }
            return scene + (history::any_dirty() ? "*" : "");
        }

        void update_os_title(const editor_context_t& ctx)
        {
            static std::string current;
            const std::string title = scene_title(ctx) + " - tau-editor";
            if (title == current) { return; }

            current = title;
            SDL_SetWindowTitle(window::handle(), title.c_str());
        }

        void draw_menus(editor_context_t& ctx)
        {
            if (begin_menu("File"))
            {
                commands::menu_item(ctx, command_e::PROJECT_MANAGER);

                ImGui::Separator();
                commands::menu_item(ctx, command_e::NEW_SCENE);
                commands::menu_item(ctx, command_e::OPEN_SCENE);

                ImGui::Separator();
                commands::menu_item(ctx, command_e::SAVE);
                commands::menu_item(ctx, command_e::SAVE_SCENE_AS);
                if (prefab_stage::is_open()) { commands::menu_item(ctx, command_e::CLOSE_PREFAB); }

                ImGui::Separator();
                commands::menu_item(ctx, command_e::QUIT, "Exit");
                end_menu();
            }

            if (begin_menu("Edit"))
            {
                const std::string undo = history::can_undo() ? "Undo " + std::string(history::undo_label()) : "Undo";
                const std::string redo = history::can_redo() ? "Redo " + std::string(history::redo_label()) : "Redo";
                commands::menu_item(ctx, command_e::UNDO, undo.c_str());
                commands::menu_item(ctx, command_e::REDO, redo.c_str());

                ImGui::Separator();
                commands::menu_item(ctx, command_e::SETTINGS);
                commands::menu_item(ctx, command_e::PROJECT_SETTINGS);
                commands::menu_item(ctx, command_e::GRAPHICS_SETTINGS);
                end_menu();
            }

            if (begin_menu("Entity"))
            {
                commands::menu_item(ctx, command_e::CREATE_ENTITY);
                commands::menu_item(ctx, command_e::DUPLICATE_ENTITIES);
                commands::menu_item(ctx, command_e::RENAME_ENTITY);
                commands::menu_item(ctx, command_e::DELETE_ENTITIES);

                ImGui::Separator();
                commands::menu_item(ctx, command_e::FRAME_SELECTION);
                commands::menu_item(ctx, command_e::DESELECT);

                ImGui::Separator();
                commands::menu_item(ctx, command_e::REVERT_PREFAB);
                commands::menu_item(ctx, command_e::APPLY_PREFAB);
                commands::menu_item(ctx, command_e::UNPACK_PREFAB);
                end_menu();
            }

            if (begin_menu("Debug"))
            {
                commands::menu_item(ctx, command_e::CAPTURE_GPU_FRAME,
                                    renderer::renderdoc::active() ? nullptr : "Capture GPU Frame (needs RenderDoc)");
                ImGui::Separator();
                commands::menu_item(ctx, command_e::FREEZE_CULLING);
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip(
                        "Keep the culling camera, its Hi-Z and the LOD levels; fly around to see what it drew.");
                }
                commands::menu_item(ctx, command_e::STATS);
                commands::menu_item(ctx, command_e::PROFILER);
                commands::menu_item(ctx, command_e::WATCH);
                commands::menu_item(ctx, command_e::RENDER_DEBUG);
                commands::menu_item(ctx, command_e::THEME);
                end_menu();
            }
        }

        // glyphs as lines, sized by the font
        void draw_glyph(ImDrawList* draw, button_e kind, ImVec2 center, f32 size, ImU32 color)
        {
            const f32 thickness = std::max(1.0f, std::round(ImGui::GetFontSize() / 15.0f));
            const f32 h = std::round(size * 0.5f);
            // whole pixels: ImGui's lines add the half pixel
            const ImVec2 c = {std::floor(center.x), std::floor(center.y)};
            switch (kind)
            {
            case button_e::MINIMIZE: draw->AddLine({c.x - h, c.y}, {c.x + h, c.y}, color, thickness); break;
            case button_e::MAXIMIZE:
                if (window::maximized())
                {
                    // restore: a window in front of another
                    const f32 o = std::round(size * 0.2f);
                    draw->AddRect({c.x - h, c.y - h + o}, {c.x + h - o, c.y + h}, color, 0.0f, 0, thickness);
                    // a polyline gets no half pixel of its own
                    const f32 x0 = c.x - h + o + 0.5f, x1 = c.x + h - 0.5f;
                    const f32 y0 = c.y - h + 0.5f, y1 = c.y + h - o - 0.5f;
                    const ImVec2 back[] = {
                        {x0,     y0 + o},
                        {x0,     y0    },
                        {x1,     y0    },
                        {x1,     y1    },
                        {x1 - o, y1    },
                    };
                    draw->AddPolyline(back, IM_ARRAYSIZE(back), color, ImDrawFlags_None, thickness);
                }
                else
                {
                    draw->AddRect({c.x - h, c.y - h}, {c.x + h, c.y + h}, color, 0.0f, 0, thickness);
                }
                break;
            case button_e::CLOSE:
                draw->AddLine({c.x - h, c.y - h}, {c.x + h, c.y + h}, color, thickness);
                draw->AddLine({c.x - h, c.y + h}, {c.x + h, c.y - h}, color, thickness);
                break;
            }
        }

        void window_button(button_e kind, command_e command, ImVec2 pos, ImVec2 size)
        {
            const ImVec2 end = {pos.x + size.x, pos.y + size.y};
            ImGui::SetCursorScreenPos(pos);
            ImGui::PushID(static_cast<int>(kind));
            const bool clicked = ImGui::InvisibleButton("##window_button", size);
            ImGui::PopID();
            const bool held = ImGui::IsItemActive();
            const bool hovered = ImGui::IsItemHovered();

            ImDrawList* draw = ImGui::GetWindowDrawList();
            ImU32 glyph = ImGui::GetColorU32(ImGuiCol_Text);
            if (hovered || held)
            {
                if (kind == button_e::CLOSE)
                {
                    draw->AddRectFilled(pos, end,
                                        held ? ImGui::GetColorU32(theme::over(theme::color_e::ERROR_BASE,
                                                                              theme::color_e::CANVAS, 0.25f))
                                             : theme::color(theme::color_e::ERROR_BASE));
                    glyph = theme::color(theme::color_e::ON_ERROR);
                }
                else
                {
                    draw->AddRectFilled(pos, end, theme::color(theme::color_e::HOVER, held ? 2.0f : 1.0f));
                }
            }
            draw_glyph(draw, kind, {pos.x + size.x * 0.5f, pos.y + size.y * 0.5f},
                       std::round(ImGui::GetFontSize() * 0.67f), glyph);

            if (clicked) { commands::push(command); }
            const char* tip = kind == button_e::MINIMIZE ? "Minimize"
                              : kind == button_e::CLOSE  ? "Close"
                              : window::maximized()      ? "Restore"
                                                         : "Maximize";
            commands::tooltip(command, tip);
        }

        // centred on the window (else from from_x) or at from_x; an ellipsis where it meets to_x
        void draw_title(const std::string& title, f32 from_x, f32 to_x, bool centred, ImU32 color)
        {
            const ImVec2 size = ImGui::CalcTextSize(title.c_str());
            const f32 y = std::round(g_bar.GetCenter().y - size.y * 0.5f);
            const f32 x = centred ? std::max(std::round(g_bar.GetCenter().x - size.x * 0.5f), from_x) : from_x;
            if (x >= to_x) { return; }
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), {x, y}, {to_x, y + size.y}, to_x, title.c_str(),
                                      nullptr, &size);
            ImGui::PopStyleColor();
        }

        // the play controls and the game library's build: one group centred on the bar, measured before it is drawn
        enum class part_e : u8
        {
            PLAY,
            STOP,
            PLAYING,
            RELOAD_PENDING,
            REPLAY,
            MUTE,
            SEPARATOR,
            RECOMPILE,
            PROGRESS,
            CANCEL,
            BUILD_FAILED,
        };

        constexpr const char* PLAYING_TEXT = "Playing";
        constexpr const char* RELOAD_TEXT = "Reload pending";
        constexpr const char* FAILED_TEXT = "Build failed";

        std::vector<part_e> play_parts(const editor_context_t& ctx)
        {
            std::vector<part_e> parts;
            if (ctx.mode == editor_mode_e::EDIT) { parts.push_back(part_e::PLAY); }
            else
            {
                parts.push_back(part_e::STOP);
                parts.push_back(part_e::PLAYING);
                if (game_code::reload_pending()) { parts.push_back(part_e::RELOAD_PENDING); }
            }
            parts.push_back(part_e::REPLAY);
            parts.push_back(part_e::MUTE);
            parts.push_back(part_e::SEPARATOR);
            parts.push_back(part_e::RECOMPILE);
            if (game_code::building())
            {
                parts.push_back(part_e::PROGRESS);
                parts.push_back(part_e::CANCEL);
            }
            else if (game_code::build_failed()) { parts.push_back(part_e::BUILD_FAILED); }
            return parts;
        }

        f32 chip_width(const char* text)
        { return ImGui::CalcTextSize(text).x + theme::space(theme::space_e::M) * 2.0f; }

        f32 part_width(part_e part)
        {
            switch (part)
            {
            case part_e::PLAYING: return chip_width(PLAYING_TEXT);
            case part_e::BUILD_FAILED: return chip_width(FAILED_TEXT);
            case part_e::RELOAD_PENDING: return ImGui::CalcTextSize(RELOAD_TEXT).x;
            case part_e::SEPARATOR: return widgets::group_separator_width();
            case part_e::PROGRESS: return std::round(ImGui::GetFontSize() * 6.0f);
            default: return ImGui::GetFrameHeight();
            }
        }

        // the separator spaces itself
        f32 gap(part_e before, part_e part)
        { return before == part_e::SEPARATOR || part == part_e::SEPARATOR ? 0.0f : theme::space(theme::space_e::XS); }

        f32 parts_width(const std::vector<part_e>& parts)
        {
            f32 width = 0.0f;
            for (size_t i = 0; i < parts.size(); i++)
            {
                width += part_width(parts[i]) + (i > 0 ? gap(parts[i - 1], parts[i]) : 0.0f);
            }
            return width;
        }

        void draw_part(editor_context_t& ctx, part_e part)
        {
            using theme::color_e;
            switch (part)
            {
            case part_e::PLAY:
                // the green fill only while it can run
                commands::icon_button(ctx, command_e::PLAY, nullptr,
                                      commands::enabled(ctx, command_e::PLAY) ? widgets::button_e::PRIMARY
                                                                              : widgets::button_e::NORMAL);
                if (prefab_stage::is_open() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                {
                    ImGui::SetTooltip("Go back to the scene to play it");
                }
                break;
            case part_e::STOP: commands::icon_button(ctx, command_e::STOP, nullptr, widgets::button_e::DANGER); break;
            case part_e::PLAYING:
                widgets::chip(PLAYING_TEXT, color_e::ACCENT, color_e::ON_ACCENT);
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Edits made while playing revert at Stop."); }
                break;
            case part_e::RELOAD_PENDING:
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::color_vec(color_e::WARNING_TEXT), "%s", RELOAD_TEXT);
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The game library was rebuilt, it reloads on Stop."); }
                break;
            case part_e::REPLAY:
                commands::icon_button(ctx, command_e::REPLAY_ON_RELOAD);
                commands::tooltip(command_e::REPLAY_ON_RELOAD,
                                  "Replay on reload: when the game library is rebuilt during Play, stop, reload and "
                                  "start Play again.");
                break;
            case part_e::MUTE:
                commands::icon_button(ctx, command_e::MUTE_SOUND, sound_edit::muted() ? "sound_off" : "sound_on");
                commands::tooltip(command_e::MUTE_SOUND, "Mute: the editor and the game in it are silent");
                break;
            case part_e::SEPARATOR:
            {
                // a rule in the middle of its width
                const ImVec2 at = ImGui::GetCursorScreenPos();
                const f32 h = ImGui::GetFrameHeight();
                const f32 line = std::max(1.0f, std::floor(ImGui::GetFontSize() / 15.0f));
                const f32 x = std::round(at.x + (part_width(part_e::SEPARATOR) - line) * 0.5f);
                ImGui::GetWindowDrawList()->AddRectFilled({x, at.y + h * 0.2f}, {x + line, at.y + h * 0.8f},
                                                          theme::color(color_e::BORDER_ELEVATED));
                break;
            }
            case part_e::RECOMPILE:
                commands::icon_button(ctx, command_e::RECOMPILE);
                commands::tooltip(command_e::RECOMPILE, "Recompile: build the game library, it reloads when done");
                break;
            case part_e::PROGRESS:
                ImGui::ProgressBar(-1.0f * static_cast<f32>(ImGui::GetTime()),
                                   {part_width(part_e::PROGRESS), ImGui::GetFrameHeight()},
                                   game_code::cancelling() ? "cancelling..." : "building...");
                break;
            case part_e::CANCEL: commands::icon_button(ctx, command_e::CANCEL_BUILD); break;
            case part_e::BUILD_FAILED:
                widgets::chip(FAILED_TEXT, color_e::ERROR_BASE, color_e::ON_ERROR);
                if (ImGui::IsItemClicked()) { show_errors(); }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The last Recompile failed: click for its errors"); }
                break;
            }
        }

        // centred on the bar, after the menus at the least; its left and right edge
        std::pair<f32, f32> draw_play_controls(editor_context_t& ctx, f32 menus_end)
        {
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, g_menu_padding);
            const std::vector<part_e> parts = play_parts(ctx);
            const f32 width = parts_width(parts);
            const f32 x = std::max(std::round(g_bar.GetCenter().x - width * 0.5f),
                                   menus_end + ImGui::GetStyle().ItemSpacing.x * 2.0f);
            // each part placed by hand: the menu bar's line keeps the menus' height for SameLine
            const f32 y = std::round(g_bar.GetCenter().y - ImGui::GetFrameHeight() * 0.5f);
            f32 at = x;
            for (size_t i = 0; i < parts.size(); i++)
            {
                if (i > 0) { at += gap(parts[i - 1], parts[i]); }
                ImGui::SetCursorScreenPos({at, y});
                draw_part(ctx, parts[i]);
                at += part_width(parts[i]);
            }
            ImGui::PopStyleVar();
            return {x, x + width};
        }
    } // namespace

    void init_title_bar()
    {
        commands::set(command_e::MINIMIZE_WINDOW,
                      {.id = "minimize_window",
                       .label = "Minimize Window",
                       .run = [](world_t&, editor_context_t&, const commands::request_t&) { window::minimize(); }});
        commands::set(
            command_e::MAXIMIZE_WINDOW,
            {.id = "maximize_window",
             .label = "Maximize Window",
             .checked = [](const editor_context_t&, u32) { return window::maximized(); },
             .run = [](world_t&, editor_context_t&, const commands::request_t&) { window::toggle_maximize(); }});
    }

    void draw_title_bar(editor_context_t& ctx)
    {
        g_bar_window = nullptr;
        g_holes.clear();

        if (ctx.project.loaded) { update_os_title(ctx); }
        const bool custom = window::custom_title_bar();
        // the OS's own bar shows the title and the buttons
        if (!custom && !ctx.project.loaded) { return; }

        g_menu_padding = ImGui::GetStyle().FramePadding;
        // a title bar twice the font's height
        const ImVec2 bar_padding =
            custom ? ImVec2(g_menu_padding.x, std::round(ImGui::GetFontSize() * 0.5f)) : g_menu_padding;
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, bar_padding);
        if (!ImGui::BeginMainMenuBar())
        {
            ImGui::PopStyleVar();
            return;
        }

        g_bar_window = ImGui::GetCurrentWindow();
        g_bar = g_bar_window->MenuBarRect();

        // the logo in a square the bar's height before the menus, part of the drag area
        if (custom)
        {
            const f32 height = g_bar.GetHeight();
            const f32 side = std::round(height * 2.0f / 3.0f);
            const f32 inset = std::floor((height - side) * 0.5f);
            logo::draw(ImGui::GetWindowDrawList(), {g_bar.Min.x + inset, g_bar.Min.y + inset}, side);
            ImGui::SetCursorScreenPos({g_bar.Min.x + height, ImGui::GetCursorScreenPos().y});
        }
        const f32 menus_start = ImGui::GetCursorScreenPos().x;

        if (ctx.project.loaded) { draw_menus(ctx); }
        const f32 menus_end = ImGui::GetCursorScreenPos().x;
        g_holes.push_back({
            {menus_start, g_bar.Min.y},
            {menus_end,   g_bar.Max.y}
        });

        // the play controls in the middle (in the menu bar under the OS's title bar too)
        f32 controls_x = g_bar.Max.x;
        if (ctx.project.loaded)
        {
            const auto [from, to] = draw_play_controls(ctx, menus_end);
            controls_x = from;
            g_holes.push_back({
                {from, g_bar.Min.y},
                {to,   g_bar.Max.y}
            });
        }

        if (custom)
        {
            const f32 spacing = ImGui::GetStyle().ItemSpacing.x * 2.0f;
            const ImVec2 button = {std::round(ImGui::GetFontSize() * 46.0f / 15.0f), g_bar.GetHeight()};
            const f32 buttons_x = g_bar.Max.x - button.x * 3.0f;

            // a project's title after the menus, cut first; the launcher's alone in the middle
            if (ctx.project.loaded)
            {
                const std::string title =
                    std::filesystem::path(ctx.project.file).stem().string() + "  -  " + scene_title(ctx);
                draw_title(title, menus_end + spacing, std::min(controls_x, buttons_x) - spacing, false,
                           theme::color(theme::color_e::TEXT_MUTED));
            }
            else
            {
                draw_title("tau-editor", menus_end + spacing, buttons_x - spacing, true,
                           ImGui::GetColorU32(ImGuiCol_Text));
            }

            window_button(button_e::MINIMIZE, command_e::MINIMIZE_WINDOW, {buttons_x, g_bar.Min.y}, button);
            window_button(button_e::MAXIMIZE, command_e::MAXIMIZE_WINDOW, {buttons_x + button.x, g_bar.Min.y}, button);
            window_button(button_e::CLOSE, command_e::QUIT, {buttons_x + button.x * 2.0f, g_bar.Min.y}, button);
            g_holes.push_back({
                {buttons_x, g_bar.Min.y},
                g_bar.Max
            });
        }

        ImGui::PopStyleVar();
        ImGui::EndMainMenuBar();
    }

    void publish_title_bar()
    {
        if (!window::custom_title_bar()) { return; }

        const ImGuiViewport* main = ImGui::GetMainViewport();
        const ImVec2 origin = main->Pos;
        g_published.clear();
        auto publish = [&](const ImRect& rect)
        {
            g_published.push_back({
                {rect.Min.x - origin.x, rect.Min.y - origin.y},
                {rect.Max.x - origin.x, rect.Max.y - origin.y}
            });
        };

        window::rect_t bar = {};
        if (g_bar_window)
        {
            // a click on the bar closes an open popup first, as anywhere else
            if (!ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
            {
                bar = {
                    {g_bar.Min.x - origin.x, g_bar.Min.y - origin.y},
                    {g_bar.Max.x - origin.x, g_bar.Max.y - origin.y}
                };
            }
            for (const ImRect& hole : g_holes) { publish(hole); }

            // windows in front of the bar take their clicks: later in display order, popups and tooltips always
            bool in_front = false;
            for (ImGuiWindow* other : GImGui->Windows)
            {
                if (other == g_bar_window)
                {
                    in_front = true;
                    continue;
                }
                if (!other->Active || other->Hidden || other->RootWindow != other || other->Viewport != main)
                {
                    continue;
                }
                const bool layered = other->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip);
                if (!in_front && !layered) { continue; }

                ImRect covered = other->Rect();
                covered.ClipWithFull(g_bar);
                if (covered.Min.x < covered.Max.x && covered.Min.y < covered.Max.y) { publish(covered); }
            }
        }

        window::set_title_bar(
            {.bar = bar, .holes = g_published, .resize_border = ImGui::GetStyle().WindowBorderHoverPadding});
    }
} // namespace tau::editor::panels
