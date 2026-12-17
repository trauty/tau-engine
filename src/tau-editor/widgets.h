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
    // on the elevated surface (ImGui's takes the selection colour), the label in the heading font
    bool collapsing_header(const char* label, ImGuiTreeNodeFlags flags = 0);
    // a pill of text at the frame height: Playing
    void chip(const char* text, theme::color_e fill, theme::color_e ink);

    std::string_view asset_file_name(std::string_view path);

    bool asset_unsaved(asset_handle_t handle);

    // true for a model's part: the read-only note, Extract when its editor has one
    bool part_note(world_t& world, u64 asset_type_hash, const std::string& path);

    bool asset_slot(world_t& world, const char* label, u64 asset_type_hash, asset_handle_t handle,
                    asset_handle_t& out_handle, const std::string& popup_id, bool* out_remove = nullptr,
                    const char* empty_text = "None", u32 data_type = 0);

    // a linear colour (3 or 4 floats): the numbers as stored, the swatch and its picker in ImGui's sRGB
    bool color_edit(const char* label, f32* value, u32 count, ImGuiColorEditFlags flags = 0);
} // namespace tau::editor::widgets
