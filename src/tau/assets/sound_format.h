#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_SOUND_MAGIC = 0x444e5354; // "TSND"
    constexpr u32 TAU_SOUND_VERSION = 1;

    // then size bytes: 16 bit interleaved samples, or the mp3 / ogg file
    struct sound_header_t
    {
        u32 magic = TAU_SOUND_MAGIC;
        u32 version = TAU_SOUND_VERSION;
        // audio::sound_format_e
        u8 format = 0;
        // as heard: 1 or 2
        u8 channels = 0;
        // the file is stereo, heard as one
        u8 mixed_down = 0;
        u8 _pad = 0;
        // the source's
        u32 rate = 0;
        // at audio::SAMPLE_RATE
        u64 frames = 0;
        // a factor
        f32 gain = 1.0f;
        u32 _pad2 = 0;
        u64 size = 0;
    };
} // namespace tau
