#include "toolbar.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/game_code.h"
#include "tau-editor/handles.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"

#include <algorithm>
#include <cmath>

namespace tau::editor::panels
{
    namespace
    {
        void tool_button(const editor_context_t& ctx, commands::command_e command, const char* tooltip)
        {
            commands::icon_button(ctx, command);
            commands::tooltip(command, tooltip);
            ImGui::SameLine(0.0f, theme::space(theme::space_e::XXS));
        }

        // a thin rule between groups
        void separator()
        {
            ImGui::SameLine(0.0f, theme::space(theme::space_e::S));
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const f32 h = ImGui::GetFrameHeight();
            const f32 line = std::max(1.0f, std::floor(ImGui::GetFontSize() / 15.0f));
            ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(pos.x, pos.y + h * 0.2f),
                                                      ImVec2(pos.x + line, pos.y + h * 0.8f),
                                                      theme::color(theme::color_e::BORDER_ELEVATED));
            ImGui::Dummy(ImVec2(line, h));
            ImGui::SameLine(0.0f, theme::space(theme::space_e::S));
        }
    } // namespace

    void draw_toolbar(world_t&, editor_context_t& ctx)
    {
        // one row of buttons at any UI scale
        const f32 height = ImGui::GetFrameHeight() + ImGui::GetStyle().WindowPadding.y * 2.0f;
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, height), ImVec2(FLT_MAX, height));

        ImGuiWindowClass window_class;
        window_class.DockNodeFlagsOverrideSet =
            ImGuiDockNodeFlags_NoResize | (ImGuiDockNodeFlags)ImGuiDockNodeFlags_NoTabBar;
        ImGui::SetNextWindowClass(&window_class);

        ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
        // part of the window's frame
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::color_vec(theme::color_e::CANVAS));
        ImGui::Begin("Toolbar", nullptr, flags);
        ImGui::PopStyleColor();
        // docking ignores size constraints: the node takes the height, the central node the rest
        if (ImGuiDockNode* node = ImGui::GetWindowDockNode(); node && node->SizeRef.y != height)
        {
            ImGui::DockBuilderSetNodeSize(node->ID, ImVec2(node->Size.x, height));
        }

        using commands::command_e;
        tool_button(ctx, command_e::SELECT_TOOL, "Select only");
        tool_button(ctx, command_e::MOVE_TOOL, "Move");
        tool_button(ctx, command_e::ROTATE_TOOL, "Rotate");
        tool_button(ctx, command_e::SCALE_TOOL, "Scale");

        separator();
        commands::icon_button(ctx, command_e::HANDLE_SPACE, handles::local() ? "space.local" : "space.world");
        commands::tooltip(command_e::HANDLE_SPACE, handles::local()
                                                       ? "Handle axes: the entity's own (click: the world's)"
                                                       : "Handle axes: the world's (click: the entity's own)");

        ImGui::SameLine(0.0f, theme::space(theme::space_e::XXS));
        if (widgets::icon_button("##snap", "snap", "Snap steps, used while Ctrl is held during a drag"))
        {
            ImGui::OpenPopup("SnapSettings");
        }
        if (ImGui::BeginPopup("SnapSettings"))
        {
            const bool edited = handles::edit_snaps(120.0f);
            ImGui::TextDisabled("Hold Ctrl while dragging");
            if (edited) { settings::save(); }
            ImGui::EndPopup();
        }

        separator();

        if (ctx.mode == editor_mode_e::EDIT)
        {
            // the green fill only while it can run
            commands::icon_button(ctx, command_e::PLAY, nullptr,
                                  commands::enabled(ctx, command_e::PLAY) ? widgets::button_e::PRIMARY
                                                                          : widgets::button_e::NORMAL);
            if (prefab_stage::is_open() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("Go back to the scene to play it");
            }
        }
        else
        {
            commands::icon_button(ctx, command_e::STOP, nullptr, widgets::button_e::DANGER);

            ImGui::SameLine();
            widgets::chip("Playing", theme::color_e::ACCENT, theme::color_e::ON_ACCENT);
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Edits made while playing revert at Stop."); }

            if (game_code::reload_pending())
            {
                ImGui::SameLine();
                ImGui::TextColored(theme::color_vec(theme::color_e::WARNING_TEXT), "Reload pending");
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The game library was rebuilt, it reloads on Stop."); }
            }
        }

        ImGui::SameLine(0.0f, theme::space(theme::space_e::XXS));
        commands::icon_button(ctx, command_e::REPLAY_ON_RELOAD);
        commands::tooltip(command_e::REPLAY_ON_RELOAD,
                          "Replay on reload: when the game library is rebuilt during Play, stop, reload and start Play "
                          "again.");

        ImGui::End();
    }
} // namespace tau::editor::panels
