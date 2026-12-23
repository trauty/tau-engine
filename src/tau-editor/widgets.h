#pragma once

#include "imgui.h"
#include "tau-editor/theme.h"
#include "tau/asset.h"

#include <string>
#include <string_view>

namespace tau { struct world_t; }

namespace tau::editor::widgets
{
    enum class button_e : u8
    {
        NORMAL,
        // the main action: Play, Save
        PRIMARY,
        // a toggle that is on: the active tool
        TOGGLED,
        // red under the mouse: Stop
        DANGER,
    };

    // the colours of a kind of button until pop_button_colors
    void push_button_colors(button_e kind);
    void pop_button_colors();

    // ImGui's, the green fill kept under the mouse
    bool checkbox(const char* label, bool* value);
    // ImGui's, the dot in the accent (the theme's tick is dark, for the green fill)
    bool radio_button(const char* label, bool active);
    // on the elevated surface (ImGui's takes the selection colour), the label in the heading font after the icon
    bool collapsing_header(const char* label, ImGuiTreeNodeFlags flags = 0, std::string_view icon = {});
    // a pill of text at the frame height: Playing
    void chip(const char* text, theme::color_e fill, theme::color_e ink);
    // a thin rule between groups of buttons on one line, with their spacing; its width with that spacing
    void group_separator();
    f32 group_separator_width();

    // a square button with an icon (icons.h), tooltip on hover: clear until hovered; on, primary and danger buttons
    // draw the Fill glyph; small: the text line's height
    bool icon_button(const char* id, std::string_view icon, const char* tooltip, button_e kind = button_e::NORMAL,
                     bool on = false, bool small = false);

    // a value's row in an inspector: the label in the left column (Text Secondary, cut with an ellipsis, whole in a
    // tooltip), the next widget at the value column with the rest of the row; returns the widget's id ("##label")
    std::string label_column(const char* label);
    // room at the right end of the rows that follow, their values stay in the column of the others
    void push_row_end(f32 width);
    void pop_row_end();
    // the value column's screen x on the row label_column started
    f32 value_column_x();
    // a text's row; more than one line: Enter starts a new one
    bool text_edit(const char* label, std::string& text, u32 lines = 1);
    // what keeps something from working, in the warnings' colour with their icon
    void warning(const std::string& text);
    // ImGui's, its text as large as elsewhere on a zoomed canvas
    void tooltip(const char* text);
    // the hovered field's tooltip, its whole label first when the column cut it
    void field_tooltip(const char* text);

    std::string_view asset_file_name(std::string_view path);

    bool asset_unsaved(asset_handle_t handle);

    // true for a model's part: the read-only note, Extract when its editor has one
    bool part_note(world_t& world, u64 asset_type_hash, const std::string& path);

    bool asset_slot(world_t& world, const char* label, u64 asset_type_hash, asset_handle_t handle,
                    asset_handle_t& out_handle, const std::string& popup_id, bool* out_remove = nullptr,
                    const char* empty_text = "None", u32 data_type = 0);

    // a linear colour (3 or 4 floats): the numbers as stored, the swatch and its picker in ImGui's sRGB; the label in
    // the label column; NoInputs: the swatch alone, the numbers in its picker
    bool color_edit(const char* label, f32* value, u32 count, ImGuiColorEditFlags flags = 0);
} // namespace tau::editor::widgets
