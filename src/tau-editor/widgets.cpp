#include "widgets.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/particles/compile.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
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

        // the row label_column started: its value column, and its label when cut and hovered
        f32 g_value_x = 0.0f;
        std::string g_cut_label;
        i32 g_cut_frame = -1;
        // push_row_end's
        f32 g_row_end = 0.0f;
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
        ImGuiWindow* window = ImGui::GetCurrentWindow();
        if (window->SkipItems) { return false; }

        // a box of the font's size in the middle of the row, the label after it; the label toggles too
        const ImGuiStyle& style = ImGui::GetStyle();
        const char* end = ImGui::FindRenderedTextEnd(label);
        const ImVec2 text = ImGui::CalcTextSize(label, end);
        const f32 row = ImGui::GetFrameHeight();
        const f32 side = std::min(std::round(ImGui::GetFontSize()), row);
        const f32 width = side + (text.x > 0.0f ? style.ItemInnerSpacing.x + text.x : 0.0f);
        const ImVec2 pos = ImGui::GetCursorScreenPos();

        const bool clicked = ImGui::InvisibleButton(label, ImVec2(width, row));
        const ImGuiID id = ImGui::GetItemID();
        if (clicked)
        {
            *value = !*value;
            ImGui::MarkItemEdited(id);
        }
        const bool hovered = ImGui::IsItemHovered();
        const bool held = ImGui::IsItemActive();
        const bool on = *value;

        const ImVec2 min(pos.x, std::round(pos.y + (row - side) * 0.5f));
        const ImVec2 max(min.x + side, min.y + side);
        const f32 rounding = theme::radius(theme::radius_e::SMALL);
        const f32 line = std::max(1.0f, std::floor(ImGui::GetFontSize() / 15.0f));
        ImDrawList* draw = window->DrawList;
        // on: the selection's tint, a green edge and tick; off: a recessed box
        draw->AddRectFilled(min, max, ImGui::GetColorU32(theme::color_vec(color_e::CANVAS)), rounding);
        if (on)
        {
            draw->AddRectFilled(min, max,
                                ImGui::GetColorU32(theme::color_vec(color_e::ACCENT_SUBTLE, hovered ? 1.5f : 1.0f)),
                                rounding);
        }
        else if (hovered)
        {
            draw->AddRectFilled(min, max, ImGui::GetColorU32(theme::color_vec(color_e::HOVER, held ? 2.0f : 1.0f)),
                                rounding);
        }
        const color_e edge = on ? (hovered ? color_e::ACCENT_HOVER : color_e::ACCENT)
                                : (hovered ? color_e::TEXT_DISABLED : color_e::BORDER_ELEVATED);
        draw->AddRect(min, max, ImGui::GetColorU32(theme::color_vec(edge)), rounding, 0, line);
        if (on)
        {
            const f32 pad = std::max(2.0f, std::floor(side / 5.0f));
            ImGui::RenderCheckMark(draw, ImVec2(min.x + pad, min.y + pad),
                                   ImGui::GetColorU32(theme::color_vec(color_e::ACCENT_HOVER)), side - pad * 2.0f);
        }
        if (text.x > 0.0f)
        {
            ImGui::RenderText(ImVec2(max.x + style.ItemInnerSpacing.x, pos.y + style.FramePadding.y), label, end);
        }
        ImGui::RenderNavCursor(ImRect(pos, ImVec2(pos.x + width, pos.y + row)), id);
        return clicked;
    }

    bool radio_button(const char* label, bool active)
    {
        ImGui::PushStyleColor(ImGuiCol_CheckMark, theme::color_vec(theme::color_e::ACCENT));
        const bool clicked = ImGui::RadioButton(label, active);
        ImGui::PopStyleColor();
        return clicked;
    }

    bool collapsing_header(const char* label, ImGuiTreeNodeFlags flags, std::string_view icon)
    {
        using theme::color_e;
        ImGui::PushStyleColor(ImGuiCol_Header, theme::color_vec(color_e::SURFACE_ELEVATED));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, theme::over(color_e::SURFACE_ELEVATED, color_e::HOVER, 2.0f));
        ImFont* heading = theme::heading_font();
        if (heading) { ImGui::PushFont(heading, 0.0f); }

        // spaces hold the icon's room before the label: the icon draws over them in its own colour
        const f32 icon_size = icons::size();
        const ImGuiStyle& style = ImGui::GetStyle();
        std::string text = label;
        if (!icon.empty())
        {
            const f32 space = std::max(ImGui::CalcTextSize(" ").x, 1.0f);
            const i32 count = static_cast<i32>(std::ceil((icon_size + style.ItemInnerSpacing.x) / space));
            text = std::string(static_cast<size_t>(count), ' ') + label;
            // the id as without the icon's room
            if (!std::strstr(label, "###")) { text += std::string("###") + label; }
        }
        const bool open = ImGui::CollapsingHeader(text.c_str(), flags);
        if (!icon.empty())
        {
            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            // after the arrow, as ImGui's tree nodes lay out a framed label
            const f32 x = min.x + ImGui::GetFontSize() + style.FramePadding.x * 3.0f + icon_size * 0.5f;
            // the label's colour unless it is the plain text colour: then the quieter one
            const ImVec4 ink = ImGui::GetStyleColorVec4(ImGuiCol_Text);
            const ImVec4 plain = theme::color_vec(color_e::TEXT);
            const bool is_plain = ink.x == plain.x && ink.y == plain.y && ink.z == plain.z && ink.w == plain.w;
            icons::draw(ImGui::GetWindowDrawList(), icon, ImVec2(x, (min.y + max.y) * 0.5f), icon_size,
                        ImGui::GetColorU32(is_plain ? theme::color_vec(color_e::TEXT_SECONDARY) : ink));
        }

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

    f32 group_separator_width()
    { return std::max(1.0f, std::floor(ImGui::GetFontSize() / 15.0f)) + theme::space(theme::space_e::S) * 2.0f; }

    void group_separator()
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

    bool icon_button(const char* id, std::string_view icon, const char* tooltip, button_e kind, bool on, bool small)
    {
        using theme::color_e;
        const f32 side = small ? ImGui::GetTextLineHeight() : ImGui::GetFrameHeight();
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const bool clicked = ImGui::InvisibleButton(id, ImVec2(side, side));
        const bool hovered = ImGui::IsItemHovered();
        const bool held = ImGui::IsItemActive();
        if (on) { kind = button_e::TOGGLED; }

        ImVec4 fill(0.0f, 0.0f, 0.0f, 0.0f);
        color_e ink = hovered ? color_e::TEXT : color_e::TEXT_SECONDARY;
        switch (kind)
        {
        case button_e::NORMAL:
            if (hovered) { fill = theme::color_vec(color_e::HOVER, held ? 2.0f : 1.0f); }
            break;
        case button_e::PRIMARY:
            fill = theme::color_vec(held ? color_e::ACCENT_PRESSED : hovered ? color_e::ACCENT_HOVER : color_e::ACCENT);
            ink = color_e::ON_ACCENT;
            break;
        case button_e::TOGGLED:
            fill = theme::color_vec(hovered && !held ? color_e::INFO_TEXT : color_e::INFO_BASE);
            ink = color_e::ON_INFO;
            break;
        case button_e::DANGER:
            if (hovered)
            {
                fill = held ? theme::over(color_e::ERROR_BASE, color_e::CANVAS, 0.25f)
                            : theme::color_vec(color_e::ERROR_BASE);
                ink = color_e::ON_ERROR;
            }
            break;
        }

        ImDrawList* draw = ImGui::GetWindowDrawList();
        if (fill.w > 0.0f)
        {
            draw->AddRectFilled(pos, ImVec2(pos.x + side, pos.y + side), ImGui::GetColorU32(fill),
                                theme::radius(theme::radius_e::SMALL));
        }
        const icons::style_e style = kind == button_e::NORMAL ? icons::style_e::REGULAR : icons::style_e::FILL;
        const f32 size = small ? ImGui::GetFontSize() : icons::size();
        icons::draw(draw, icon, ImVec2(pos.x + side * 0.5f, pos.y + side * 0.5f), size,
                    ImGui::GetColorU32(theme::color_vec(ink)), style);

        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
        {
            widgets::tooltip(tooltip);
        }
        return clicked;
    }

    void push_row_end(f32 width)
    {
        IM_ASSERT(g_row_end == 0.0f);
        ImGuiWindow* window = ImGui::GetCurrentWindow();
        window->WorkRect.Max.x -= width;
        window->ContentRegionRect.Max.x -= width;
        g_row_end = width;
    }

    void pop_row_end()
    {
        ImGuiWindow* window = ImGui::GetCurrentWindow();
        window->WorkRect.Max.x += g_row_end;
        window->ContentRegionRect.Max.x += g_row_end;
        g_row_end = 0.0f;
    }

    std::string label_column(const char* label)
    {
        const char* end = ImGui::FindRenderedTextEnd(label);
        const ImGuiStyle& style = ImGui::GetStyle();
        const ImGuiWindow* window = ImGui::GetCurrentWindow();
        // the row from the window's (or table cell's) left edge: values line up across nesting, labels indent
        const f32 left = window->WorkRect.Min.x;
        const f32 right = window->WorkRect.Max.x;
        const f32 em = ImGui::GetFontSize();
        const f32 column = std::min((right + g_row_end - left) * theme::label_share(), theme::LABEL_MAX_EM * em);
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const f32 value_x = std::round(std::max(left + column, pos.x + style.ItemInnerSpacing.x));
        const f32 label_right = value_x - style.ItemInnerSpacing.x;
        const f32 height = ImGui::GetFrameHeight();

        if (end != label && label_right > pos.x)
        {
            const ImRect rect(pos, ImVec2(label_right, pos.y + height));
            ImGui::ItemSize(rect.GetSize());
            ImGui::ItemAdd(rect, 0);
            const ImVec2 size = ImGui::CalcTextSize(label, end);
            ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::TEXT_SECONDARY));
            ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), ImVec2(pos.x, pos.y + style.FramePadding.y),
                                      ImVec2(label_right, rect.Max.y), label_right, label, end, &size);
            ImGui::PopStyleColor();
            if (size.x > label_right - pos.x &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled))
            {
                g_cut_label.assign(label, end);
                g_cut_frame = ImGui::GetFrameCount();
                tooltip(g_cut_label.c_str());
            }
            ImGui::SameLine(0.0f, 0.0f);
        }
        ImGui::SetCursorScreenPos(ImVec2(value_x, pos.y));
        ImGui::SetNextItemWidth(std::max(right - value_x, 1.0f));
        g_value_x = value_x;
        return std::string("##") + label;
    }

    f32 value_column_x() { return g_value_x; }

    bool text_edit(const char* label, std::string& text, u32 lines)
    {
        const auto resize = [](ImGuiInputTextCallbackData* data)
        {
            std::string& to = *static_cast<std::string*>(data->UserData);
            to.resize(static_cast<size_t>(data->BufTextLen));
            data->Buf = to.data();
            return 0;
        };
        std::string now = text;
        if (now.capacity() < 32) { now.reserve(32); }
        const std::string id = label_column(label);
        constexpr ImGuiInputTextFlags FLAGS = ImGuiInputTextFlags_CallbackResize;
        const f32 height =
            static_cast<f32>(lines) * ImGui::GetTextLineHeight() + 2.0f * ImGui::GetStyle().FramePadding.y;
        const bool changed =
            lines > 1 ? ImGui::InputTextMultiline(id.c_str(), now.data(), now.capacity() + 1, {-FLT_MIN, height},
                                                  FLAGS | ImGuiInputTextFlags_WordWrap, resize, &now)
                      : ImGui::InputText(id.c_str(), now.data(), now.capacity() + 1, FLAGS, resize, &now);
        if (changed) { text = now.c_str(); }
        return changed;
    }

    void warning(const std::string& text)
    {
        ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
        ImGui::TextWrapped("%s", icons::label("console.warning", text).c_str());
        ImGui::PopStyleColor();
    }

    void tooltip(const char* text)
    {
        theme::push_zoom(1.0f);
        ImGui::SetTooltip("%s", text);
        theme::pop_zoom();
    }

    void field_tooltip(const char* text)
    {
        if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) { return; }
        if (g_cut_frame == ImGui::GetFrameCount())
        {
            if (text) { tooltip((g_cut_label + "\n" + text).c_str()); }
            else
            {
                tooltip(g_cut_label.c_str());
            }
        }
        else if (text) { tooltip(text); }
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
                // an effect's kernels are nobody's to pick
                if (particles::detail::is_kernels_path(path)) { continue; }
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

        label_column(label);

        const f32 remove_width = out_remove ? (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x) : 0.0f;
        const f32 field_width = std::max(ImGui::GetContentRegionAvail().x - remove_width, 4.0f * ImGui::GetFontSize());

        std::string name = cur_path.empty() ? empty_text : std::string(asset_file_name(cur_path));
        if (asset_unsaved(handle)) { name += "*"; }

        if (ImGui::Button((name + popup_id).c_str(), ImVec2(field_width, 0.0f)))
        {
            open_asset_picker(popup_id, asset_type_hash, data_type);
            ImGui::OpenPopup(popup_id.c_str());
        }

        if (ImGui::IsItemHovered())
        {
            tooltip(cur_path.empty() ? "nothing assigned, click to pick" : cur_path.c_str());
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
            if (icon_button(("##remove" + popup_id).c_str(), "remove", "Remove")) { *out_remove = true; }
        }

        theme::push_zoom(1.0f);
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
        theme::pop_zoom();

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
        label_column(label);

        // the swatch alone, its picker has the numbers
        const bool compact = (flags & ImGuiColorEditFlags_NoInputs) != 0;
        const f32 width = ImGui::CalcItemWidth();
        if (!compact)
        {
            ImGui::SetNextItemWidth(std::max(1.0f, width - square - style.ItemInnerSpacing.x));
            const ImGuiColorEditFlags edit = flags | ImGuiColorEditFlags_NoSmallPreview | ImGuiColorEditFlags_NoLabel;
            changed |= count == 3 ? ImGui::ColorEdit3("##edit", value, edit) : ImGui::ColorEdit4("##edit", value, edit);
            ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
        }

        f32 shown[4] = {to_srgb(value[0]), to_srgb(value[1]), to_srgb(value[2]), count == 4 ? value[3] : 1.0f};
        if (ImGui::ColorButton("##swatch", ImVec4(shown[0], shown[1], shown[2], shown[3]),
                               alpha | ImGuiColorEditFlags_NoDragDrop, {compact ? width : square, square}))
        {
            ImGui::OpenPopup("##picker");
        }
        theme::push_zoom(1.0f);
        if (ImGui::BeginPopup("##picker"))
        {
            const ImGuiColorEditFlags pick = (flags & ImGuiColorEditFlags_HDR) | alpha | ImGuiColorEditFlags_NoInputs;
            if (count == 3 ? ImGui::ColorPicker3("##pick", shown, pick) : ImGui::ColorPicker4("##pick", shown, pick))
            {
                for (u32 i = 0; i < 3; i++) { value[i] = to_linear(shown[i]); }
                if (count == 4) { value[3] = shown[3]; }
                changed = true;
            }
            if (compact)
            {
                const ImGuiColorEditFlags edit = (flags & ~ImGuiColorEditFlags_NoInputs) |
                                                 ImGuiColorEditFlags_NoSmallPreview | ImGuiColorEditFlags_NoLabel;
                ImGui::SetNextItemWidth(ImGui::GetItemRectSize().x);
                changed |=
                    count == 3 ? ImGui::ColorEdit3("##edit", value, edit) : ImGui::ColorEdit4("##edit", value, edit);
            }
            ImGui::EndPopup();
        }
        theme::pop_zoom();

        ImGui::EndGroup();
        ImGui::PopID();
        return changed;
    }
} // namespace tau::editor::widgets