#include "widgets.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace tau::editor::widgets
{
    using panels::ASSET_PAYLOAD;

    namespace
    {
        // HDR values past 1 follow the curve on
        f32 to_srgb(f32 linear)
        { return linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f; }

        f32 to_linear(f32 srgb) { return srgb <= 0.04045f ? srgb / 12.92f : std::pow((srgb + 0.055f) / 1.055f, 2.4f); }
    } // namespace

    void push_button_colors(button_e kind)
    {
        using theme::color_e;
        color_e fill = color_e::SURFACE_ELEVATED, ink = color_e::TEXT, border = color_e::BORDER_ELEVATED;
        ImVec4 hovered = theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER);
        ImVec4 held = theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER, 2.0f);
        switch (kind)
        {
        case button_e::PRIMARY:
            fill = border = color_e::ACCENT;
            ink = color_e::ON_ACCENT;
            hovered = theme::color_vec(color_e::ACCENT_HOVER);
            held = theme::color_vec(color_e::ACCENT_PRESSED);
            break;
        case button_e::TOGGLED:
            fill = border = color_e::INFO_BASE;
            ink = color_e::ON_INFO;
            hovered = theme::color_vec(color_e::INFO_TEXT);
            held = theme::color_vec(color_e::INFO_BASE);
            break;
        case button_e::DANGER:
            hovered = theme::color_vec(color_e::ERROR_BASE);
            held = theme::over(color_e::ERROR_BASE, color_e::CANVAS, 0.25f);
            break;
        case button_e::NORMAL: break;
        }
        ImGui::PushStyleColor(ImGuiCol_Button, theme::color_vec(fill));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, held);
        ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(ink));
        ImGui::PushStyleColor(ImGuiCol_Border, theme::color_vec(border));
    }

    void pop_button_colors() { ImGui::PopStyleColor(5); }

    bool checkbox(const char* label, bool* value)
    {
        using theme::color_e;
        const bool on = *value;
        if (on)
        {
            ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, theme::color_vec(color_e::ACCENT_HOVER));
            ImGui::PushStyleColor(ImGuiCol_FrameBgActive, theme::color_vec(color_e::ACCENT_PRESSED));
        }
        const bool changed = ImGui::Checkbox(label, value);
        if (on) { ImGui::PopStyleColor(2); }
        return changed;
    }

    bool radio_button(const char* label, bool active)
    {
        ImGui::PushStyleColor(ImGuiCol_CheckMark, theme::color_vec(theme::color_e::ACCENT));
        const bool clicked = ImGui::RadioButton(label, active);
        ImGui::PopStyleColor();
        return clicked;
    }

    bool collapsing_header(const char* label, ImGuiTreeNodeFlags flags)
    {
        using theme::color_e;
        ImGui::PushStyleColor(ImGuiCol_Header, theme::color_vec(color_e::SURFACE_ELEVATED));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER, 2.0f));
        ImFont* heading = theme::heading_font();
        if (heading) { ImGui::PushFont(heading, 0.0f); }
        const bool open = ImGui::CollapsingHeader(label, flags);
        if (heading) { ImGui::PopFont(); }
        ImGui::PopStyleColor(3);
        return open;
    }

    void chip(const char* text, theme::color_e fill, theme::color_e ink)
    {
        const ImVec2 text_size = ImGui::CalcTextSize(text);
        const f32 pad = theme::space(theme::space_e::M);
        const ImVec2 size(text_size.x + pad * 2.0f, ImGui::GetFrameHeight());
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        ImGui::Dummy(size);
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), theme::color(fill), size.y * 0.5f);
        draw->AddText(ImVec2(pos.x + pad, pos.y + std::round((size.y - text_size.y) * 0.5f)), theme::color(ink), text);
    }

    std::string_view asset_file_name(std::string_view path)
    {
        const size_t slash = path.find_last_of('/');
        return (slash == std::string_view::npos) ? path : path.substr(slash + 1);
    }

    bool asset_unsaved(asset_handle_t handle)
    { return handle.is_valid() && history::is_dirty({history::doc_kind_e::ASSET, handle.guid}); }

    bool part_note(world_t& world, u64 asset_type_hash, const std::string& path)
    {
        const std::optional<assets::sub_asset_path_t> part = assets::split_sub_asset(path);
        if (!part) { return false; }

        ImGui::TextDisabled("Read-only: part of its model");
        const asset_editors::asset_editor_t* editor = asset_editors::of(asset_type_hash);
        if (!editor || !editor->extract) { return true; }

        // files change in Edit only
        const bool can = !asset_files::rel_of(part->model).empty() && history::records({history::PROJECT_FILES, 0});
        ImGui::SameLine();
        ImGui::BeginDisabled(!can);
        if (ImGui::SmallButton("Extract")) { editor->extract(world, path); }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        {
            ImGui::SetTooltip(can ? "Writes an editable copy beside the model and draws the model with it"
                                  : "Writes an editable copy beside the model: in Edit, for a project model");
        }
        return true;
    }

    namespace
    {
        std::string asset_folder_label(std::string_view path)
        {
            const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(path);
            const std::string_view rest = parts ? parts->rel : path;

            const size_t slash = rest.find_last_of('/');
            const std::string_view folder =
                (slash == std::string_view::npos) ? std::string_view{} : rest.substr(0, slash);

            if (!parts) { return std::string(folder); }
            if (folder.empty()) { return std::string(parts->ns); }
            return std::string(parts->ns) + ": " + std::string(folder);
        }

        struct asset_picker_t
        {
            std::string open_id;
            char search[128] = {0};
            std::vector<std::string> candidates;
        };

        asset_picker_t asset_picker;

        bool fits(std::string_view path, u64 asset_type_hash, u32 data_type)
        { return assets::path_is(path, asset_type_hash) && (data_type == 0 || data::peek_type(path) == data_type); }

        void open_asset_picker(const std::string& popup_id, u64 asset_type_hash, u32 data_type)
        {
            asset_picker.open_id = popup_id;
            asset_picker.search[0] = '\0';
            asset_picker.candidates.clear();

            for (auto& [path, guid] : assets::locations())
            {
                if (fits(path, asset_type_hash, data_type)) { asset_picker.candidates.push_back(std::move(path)); }
            }
        }

        bool contains_ci(std::string_view haystack, std::string_view needle)
        {
            if (needle.empty()) { return true; }
            if (needle.size() > haystack.size()) { return false; }

            for (size_t i = 0; i + needle.size() <= haystack.size(); i++)
            {
                size_t j = 0;
                while (j < needle.size() && std::tolower(static_cast<unsigned char>(haystack[i + j])) ==
                                                std::tolower(static_cast<unsigned char>(needle[j])))
                {
                    j++;
                }
                if (j == needle.size()) { return true; }
            }
            return false;
        }

        constexpr f32 PICKER_WIDTH = 340.0f;
        constexpr f32 FOLDER_COLUMN = 190.0f;

        bool draw_asset_picker(u64 asset_type_hash, std::string& out_path)
        {
            const asset_type_t* type = assets::type_by_id(asset_type_hash);
            ImGui::TextDisabled("%s", type ? std::string(type->display_name).c_str() : "Unknown");

            ImGui::SetNextItemWidth(PICKER_WIDTH);
            if (ImGui::IsWindowAppearing()) { ImGui::SetKeyboardFocusHere(); }
            ImGui::InputTextWithHint("##search", "search", asset_picker.search, sizeof(asset_picker.search));

            if (ImGui::Button("Clear"))
            {
                out_path.clear();
                return true;
            }

            ImGui::Separator();

            if (asset_picker.candidates.empty())
            {
                ImGui::TextDisabled("no cooked assets of this type");
                return false;
            }

            bool chose = false;
            ImGui::BeginChild("##asset_list", ImVec2(PICKER_WIDTH, 220.0f), ImGuiChildFlags_None);

            for (const std::string& path : asset_picker.candidates)
            {
                if (!contains_ci(path, asset_picker.search)) { continue; }

                const std::string_view name = asset_file_name(path);
                const std::string row_label = std::string(name) + "##" + path;

                if (ImGui::Selectable(row_label.c_str()))
                {
                    out_path = path;
                    chose = true;
                }

                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", path.c_str()); }

                const std::string folder = asset_folder_label(path);
                if (!folder.empty())
                {
                    ImGui::SameLine(FOLDER_COLUMN);
                    ImGui::TextDisabled("%s", folder.c_str());
                }
            }

            ImGui::EndChild();
            return chose;
        }

    } // namespace

    bool asset_slot(world_t& world, const char* label, u64 asset_type_hash, asset_handle_t handle,
                    asset_handle_t& out_handle, const std::string& popup_id, bool* out_remove, const char* empty_text,
                    u32 data_type)
    {
        bool modified = false;
        const std::string cur_path = assets::path_of(handle);

        ImGui::Text("%s", label);
        ImGui::SameLine();

        const f32 remove_width = out_remove ? (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x) : 0.0f;
        const f32 field_width = std::max(ImGui::GetContentRegionAvail().x - remove_width, 60.0f);

        std::string name = cur_path.empty() ? empty_text : std::string(asset_file_name(cur_path));
        if (asset_unsaved(handle)) { name += "*"; }

        if (ImGui::Button((name + popup_id).c_str(), ImVec2(field_width, 0.0f)))
        {
            open_asset_picker(popup_id, asset_type_hash, data_type);
            ImGui::OpenPopup(popup_id.c_str());
        }

        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("%s", cur_path.empty() ? "nothing assigned, click to pick" : cur_path.c_str());
        }

        if (ImGui::BeginDragDropTarget())
        {
            // a field holds one asset
            const std::vector<std::string> paths = panels::payload_paths(ImGui::GetDragDropPayload());
            if (paths.size() == 1 && fits(paths.front(), asset_type_hash, data_type))
            {
                if (ImGui::AcceptDragDropPayload(ASSET_PAYLOAD))
                {
                    out_handle = assets::load(asset_type_hash, paths.front());
                    modified = true;
                }
            }
            ImGui::EndDragDropTarget();
        }

        if (out_remove)
        {
            ImGui::SameLine();
            if (ImGui::Button(("x" + popup_id).c_str(), ImVec2(ImGui::GetFrameHeight(), 0.0f))) { *out_remove = true; }
        }

        if (ImGui::BeginPopup(popup_id.c_str()))
        {
            std::string picked;
            if (draw_asset_picker(asset_type_hash, picked))
            {
                out_handle = picked.empty() ? asset_handle_t{} : assets::load(asset_type_hash, picked);
                modified = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        const asset_editors::asset_editor_t* editor = asset_editors::of(asset_type_hash);
        if (editor && editor->draw_inline && handle.is_valid())
        {
            ImGui::PushID(popup_id.c_str());
            ImGui::Indent();
            if (ImGui::TreeNode("Properties"))
            {
                const bool part = part_note(world, asset_type_hash, cur_path);
                ImGui::BeginDisabled(part);
                editor->draw_inline(world, handle);
                ImGui::EndDisabled();
                ImGui::TreePop();
            }
            ImGui::Unindent();
            ImGui::PopID();
        }

        return modified;
    }

    bool color_edit(const char* label, f32* value, u32 count, ImGuiColorEditFlags flags)
    {
        const ImGuiStyle& style = ImGui::GetStyle();
        const f32 square = ImGui::GetFrameHeight();
        const ImGuiColorEditFlags alpha =
            count == 3 ? ImGuiColorEditFlags_NoAlpha : ImGuiColorEditFlags_AlphaPreviewHalf;
        bool changed = false;

        ImGui::PushID(label);
        ImGui::BeginGroup();

        ImGui::SetNextItemWidth(std::max(1.0f, ImGui::CalcItemWidth() - square - style.ItemInnerSpacing.x));
        const ImGuiColorEditFlags edit = flags | ImGuiColorEditFlags_NoSmallPreview | ImGuiColorEditFlags_NoLabel;
        changed |= count == 3 ? ImGui::ColorEdit3("##edit", value, edit) : ImGui::ColorEdit4("##edit", value, edit);

        f32 shown[4] = {to_srgb(value[0]), to_srgb(value[1]), to_srgb(value[2]), count == 4 ? value[3] : 1.0f};
        ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
        if (ImGui::ColorButton("##swatch", ImVec4(shown[0], shown[1], shown[2], shown[3]),
                               alpha | ImGuiColorEditFlags_NoDragDrop))
        {
            ImGui::OpenPopup("##picker");
        }
        if (ImGui::BeginPopup("##picker"))
        {
            const ImGuiColorEditFlags pick = (flags & ImGuiColorEditFlags_HDR) | alpha | ImGuiColorEditFlags_NoInputs;
            if (count == 3 ? ImGui::ColorPicker3("##pick", shown, pick) : ImGui::ColorPicker4("##pick", shown, pick))
            {
                for (u32 i = 0; i < 3; i++) { value[i] = to_linear(shown[i]); }
                if (count == 4) { value[3] = shown[3]; }
                changed = true;
            }
            ImGui::EndPopup();
        }

        const char* end = ImGui::FindRenderedTextEnd(label);
        if (end != label)
        {
            ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
            ImGui::TextUnformatted(label, end);
        }

        ImGui::EndGroup();
        ImGui::PopID();
        return changed;
    }
} // namespace tau::editor::widgets
