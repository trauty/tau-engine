#pragma once

#include "tau/assets/import_settings.h"
#include "tau/defines.h"

#include <string>

namespace tau::cooker::sound
{
    // the cache key's part besides the format's version
    constexpr u32 COOK_VERSION = 1;

    // a .wav, .mp3 or .ogg into a .tausound: samples at 48 kHz, or the file itself
    bool cook_sound(const std::string& input_path, const std::string& output_path, const sound_import_t& settings);
    // the most bytes a cook holds, about
    u64 working_set(const std::string& input_path);
} // namespace tau::cooker::sound
