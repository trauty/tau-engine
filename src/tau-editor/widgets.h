#pragma once

#include "imgui.h"
#include "tau/asset.h"

#include <string>
#include <string_view>

namespace tau { struct world_t; }

namespace tau::editor::widgets
{
    // warnings, and values pinned elsewhere
    constexpr ImVec4 WARNING_COLOR = {1.0f, 0.6f, 0.2f, 1.0f};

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
