#pragma once

#include "tau/assets/import_settings.h"
#include "tau/defines.h"

#include <string>

namespace tau::cooker::font
{
    // the cache key's part besides the format's version
    constexpr u32 COOK_VERSION = 1;

    // a .ttf or .otf into a .taufont: its glyphs' distance fields in one atlas, metrics, kerning
    // threads: 0 all cores
    bool cook_font(const std::string& input_path, const std::string& output_path, const font_import_t& settings,
                   u32 threads);
} // namespace tau::cooker::font
