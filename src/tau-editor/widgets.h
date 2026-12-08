#pragma once

#include "tau/asset.h"

#include <string>
#include <string_view>

namespace tau { struct world_t; }

namespace tau::editor::widgets
{
    std::string_view asset_file_name(std::string_view path);

    bool asset_unsaved(asset_handle_t handle);

    // true for a model's part: the read-only note, Extract when its editor has one
    bool part_note(world_t& world, u64_t asset_type_hash, const std::string& path);

    bool asset_slot(world_t& world, const char* label, u64_t asset_type_hash, asset_handle_t handle,
                    asset_handle_t& out_handle, const std::string& popup_id, bool* out_remove = nullptr,
                    const char* empty_text = "None", u32_t data_type = 0);
} // namespace tau::editor::widgets
