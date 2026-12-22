#pragma once

#include "tau/asset.h"
#include "tau/audio/decoder.h"
#include "tau/defines.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    // kept by the asset and by every voice playing it: a reload or an unload never pulls it away
    struct sound_data_t
    {
        audio::sound_format_e format = audio::sound_format_e::PCM16;
        bool mixed_down = false;
        // PCM16
        std::vector<i16> samples;
        // MP3, VORBIS
        std::vector<u8> file;
        // opened by the load for the first voice, given back when it ends; the game's thread
        std::unique_ptr<audio::decoder_t> decoder;
    };

    struct TAU_ENGINE_API sound_t
    {
        static constexpr std::string_view type_key = "sound";

        u32 channels = 0;
        u32 source_rate = 0;
        // at audio::SAMPLE_RATE
        u64 frames = 0;
        // of the import
        f32 gain = 1.0f;
        std::shared_ptr<sound_data_t> data;

        f32 duration() const { return static_cast<f32>(static_cast<f64>(frames) / audio::SAMPLE_RATE); }
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<sound_t>
    {
        static std::optional<sound_t> load(const std::string& path, std::span<const u8> bytes);
    };
} // namespace tau
