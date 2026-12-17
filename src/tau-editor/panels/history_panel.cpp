#include "history_panel.h"

#include "imgui.h"
#include "tau-editor/history.h"
#include "tau-editor/theme.h"

#include <cstddef>
#include <limits>
#include <string>

namespace tau::editor::panels
{
    void draw_history(world_t& world, editor_context_t& ctx)
    {
        if (ImGui::Begin("History"))
        {
            static size_t shown_applied = std::numeric_limits<size_t>::max();

            const size_t applied = history::applied_count();
            const bool moved = applied != shown_applied;
            shown_applied = applied;

            size_t jump = applied;

            // click a row: undo/redo up to it
            ImGui::BeginDisabled(ctx.mode != editor_mode_e::EDIT);

            ImGui::BeginDisabled(history::floor() > 0);
            if (ImGui::Selectable("Start", applied == 0)) { jump = 0; }
            ImGui::EndDisabled();
            if (moved && applied == 0) { ImGui::SetScrollHereY(); }

            const size_t floor = history::floor();
            for (size_t i = 0; i < history::step_count(); i++)
            {
                ImGui::PushID(static_cast<i32>(i));

                const bool undone = i >= applied;
                if (undone) { ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::TEXT_DISABLED)); }

                const std::string label(history::step_label(i));
                ImGui::BeginDisabled(i + 1 < floor);
                if (ImGui::Selectable(label.c_str(), i + 1 == applied)) { jump = i + 1; }
                ImGui::EndDisabled();
                if (i + 1 < floor && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                {
                    ImGui::SetTooltip("Close the prefab to go back this far");
                }
                if (moved && i + 1 == applied) { ImGui::SetScrollHereY(); }

                if (undone) { ImGui::PopStyleColor(); }
                ImGui::PopID();
            }

            ImGui::EndDisabled();

            if (jump != applied) { history::go_to(world, ctx, jump); }
        }

        ImGui::End();
    }
} // namespace tau::editor::panels
