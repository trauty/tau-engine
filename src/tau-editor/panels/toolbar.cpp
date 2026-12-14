#include "toolbar.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/game_code.h"
#include "tau-editor/handles.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/settings.h"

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
        ImGui::Begin("Toolbar", nullptr, flags);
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
            bool edited = false;
            handles::snaps_t& snaps = handles::snaps();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::DragFloat("Move", &snaps.move, 0.05f, 0.001f, 1000.0f, "%.3f");
            edited |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::DragFloat("Rotate", &snaps.rotate_deg, 0.5f, 0.1f, 180.0f, "%.1f deg");
            edited |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::DragFloat("Scale", &snaps.scale, 0.01f, 0.001f, 10.0f, "%.3f");
            edited |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::TextDisabled("Hold Ctrl while dragging");
            if (edited) { settings::save(); }
            ImGui::EndPopup();
        }

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        if (ctx.mode == editor_mode_e::EDIT)
        {
            commands::button(ctx, command_e::PLAY);
            if (prefab_stage::is_open() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("Go back to the scene to play it");
            }
        }
        else
        {
            commands::button(ctx, command_e::STOP);

            if (game_code::reload_pending())
            {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "Reload pending");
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
