#pragma once

#include "tau/assets/import_settings.h"

#include "json/json.hpp"
#include <span>
#include <string>

namespace tau::cooker::texture
{
    // the texture cache key: bump when the output changes (this cooker, libktx / Basis, stb)
    inline constexpr u32_t COOK_VERSION = 3;
    // the lut cache key
    inline constexpr u32_t LUT_COOK_VERSION = 1;

    // once on the main thread before cooks run side by side (Basis's tables)
    void init_encoder();

    nlohmann::json prepare_meta(const std::string& input_path, const nlohmann::json& project_defaults);

    // estimated peak bytes of one cook, from the image header
    u64_t working_set(const std::string& input_path, const texture_import_t& settings);

    // threads: cores the Basis encoder may use, 0: all
    bool cook_texture(const std::string& input_path, const std::string& output_path, const texture_import_t& settings,
                      u32_t threads = 0);

    // a .cube (Adobe / Resolve, 3D or 1D, any domain) into the lut asset's RGBA16F 3D KTX2 over [0, 1]^3
    bool cook_lut(const std::string& input_path, const std::string& output_path);

    bool cook_texture_bytes(std::span<const u8_t> bytes, const std::string& extension, const std::string& output_path,
                            const texture_import_t& settings, const std::string& owner, u32_t threads = 0);
} // namespace tau::cooker::texture
