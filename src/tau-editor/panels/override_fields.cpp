#include "override_fields.h"

#include "imgui.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"

#include <algorithm>

namespace tau::editor::panels
{
    namespace
    {
        struct marks_t
        {
            std::span<const u32> set;
            std::span<const renderer::settings::pin_t> pinned;
        };

        void draw_mark(theme::color_e color)
        {
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(pos.x - 6.0f, pos.y + 1.0f),
                                                      ImVec2(pos.x - 3.0f, pos.y + ImGui::GetFrameHeight() - 1.0f),
                                                      theme::color(color));
        }

        void draw_struct(world_t& world, reflection::ref_t instance, u32 parent, const marks_t& marks,
                         std::optional<override_edit_t>& out)
        {
            for (const reflection::field_t& field : instance.type->fields)
            {
                if (field.hidden || field.not_saved || field.accessor()) { continue; }
                if (!reflection::visible(field, instance.data)) { continue; }

                const u32 path = reflection::path_hash(parent, field.id);
                ImGui::PushID(static_cast<i32>(field.id));

                if (field.type->kind == reflection::kind_e::STRUCT)
                {
                    const bool open = ImGui::TreeNodeEx(field.label, ImGuiTreeNodeFlags_DefaultOpen);
                    const char* tooltip = reflection::tooltip_of(field);
                    if (!tooltip) { tooltip = reflection::tooltip_of(*field.type); }
                    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                    {
                        ImGui::SetTooltip("%s", tooltip);
                    }
                    if (open)
                    {
                        draw_struct(world, instance.field(field), path, marks, out);
                        ImGui::TreePop();
                    }
                }
                else if (ImGui::BeginTable("##leaf", 2))
                {
                    const auto pin = std::ranges::lower_bound(marks.pinned, path, {}, &renderer::settings::pin_t::path);
                    const bool pinned = pin != marks.pinned.end() && pin->path == path;
                    const bool is_set = !pinned && std::ranges::binary_search(marks.set, path);

                    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
                    ImGui::TableSetupColumn("reset", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();

                    if (pinned || is_set)
                    {
                        draw_mark(pinned ? theme::color_e::WARNING_TEXT : theme::color_e::INFO_TEXT);
                    }

                    ImGui::BeginDisabled(pinned);
                    if (draw_field(world, instance, field) && !out) { out = override_edit_t{path, false}; }
                    ImGui::EndDisabled();
                    if (pinned && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    {
                        ImGui::SetTooltip("Pinned by --set %s", pin->text.c_str());
                    }

                    ImGui::TableNextColumn();
                    if (is_set)
                    {
                        if (ImGui::Button("x", ImVec2(ImGui::GetFrameHeight(), 0.0f)) && !out)
                        {
                            out = override_edit_t{path, true};
                        }
                        if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Reset to the default"); }
                    }
                    ImGui::EndTable();
                }

                ImGui::PopID();
            }
        }
    } // namespace

    std::optional<override_edit_t> draw_overrides(world_t& world, reflection::ref_t value, std::span<const u32> set,
                                                  std::span<const renderer::settings::pin_t> pinned)
    {
        std::optional<override_edit_t> out;
        draw_struct(world, value, 0, {set, pinned}, out);
        return out;
    }
} // namespace tau::editor::panels
