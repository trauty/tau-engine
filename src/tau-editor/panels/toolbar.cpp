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

namespace tau::editor::panels
{
    namespace
    {
        void tool_button(const editor_context_t& ctx, commands::command_e command, const char* tooltip)
        {
            commands::button(ctx, command);
            commands::tooltip(command, tooltip);
            ImGui::SameLine();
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

        commands::button(ctx, command_e::HANDLE_SPACE, handles::local() ? "Local" : "World");
        commands::tooltip(command_e::HANDLE_SPACE, "Handle axes: the entity's own, or the world's");

        ImGui::SameLine();
        if (ImGui::Button("Snap")) { ImGui::OpenPopup("SnapSettings"); }
        if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Snap steps, used while Ctrl is held during a drag"); }
        if (ImGui::BeginPopup("SnapSettings"))
        {
            const bool edited = handles::edit_snaps(120.0f);
            ImGui::TextDisabled("Hold Ctrl while dragging");
            if (edited) { settings::save(); }
            ImGui::EndPopup();
        }

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        if (ctx.mode == editor_mode_e::EDIT)
        {
            // the green fill only while it can run
            widgets::push_button_colors(commands::enabled(ctx, command_e::PLAY) ? widgets::button_e::PRIMARY
                                                                                : widgets::button_e::NORMAL);
            commands::button(ctx, command_e::PLAY);
            widgets::pop_button_colors();
            if (prefab_stage::is_open() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("Go back to the scene to play it");
            }
        }
        else
        {
            widgets::push_button_colors(widgets::button_e::DANGER);
            commands::button(ctx, command_e::STOP);
            widgets::pop_button_colors();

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

        ImGui::SameLine();
        commands::checkbox(ctx, command_e::REPLAY_ON_RELOAD);
        commands::tooltip(command_e::REPLAY_ON_RELOAD,
                          "When the game library is rebuilt during Play, stop, reload and start Play again.");

        ImGui::End();
    }
} // namespace tau::editor::panels
