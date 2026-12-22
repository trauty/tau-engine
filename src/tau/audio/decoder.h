#pragma once

#include "tau/audio/resampler.h"
#include "tau/defines.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

struct stb_vorbis;

namespace tau::audio
{
    enum class sound_format_e : u8
    {
        // 16 bit, interleaved, at SAMPLE_RATE
        PCM16,
        MP3,
        VORBIS,
    };

    // an mp3 or ogg file in memory (the caller keeps it) as samples at SAMPLE_RATE; read() and rewinding allocate
    // nothing
    struct TAU_ENGINE_API decoder_t
    {
        // null: not such a file, or more than MAX_CHANNELS; mono: both channels as one
        static std::unique_ptr<decoder_t> open(sound_format_e format, std::span<const u8> file, bool mono = false);
        ~decoder_t();
        decoder_t(const decoder_t&) = delete;
        decoder_t& operator=(const decoder_t&) = delete;

        u32 channels() const { return mono ? 1 : source_channels; }
        u32 source_rate() const { return rate; }

        // a channel each; fewer than count only at the end (loop: never, unless the file has no sound)
        u32 read(f32* const* out, u32 count, bool loop);
        // to a frame at SAMPLE_RATE; the start costs nothing, elsewhere an mp3 decodes up to it
        void seek(u64 frame);

      private:
        struct mp3_t;

        decoder_t();
        u32 read_source(f32* frames, u32 count);
        void seek_source(u64 frame);
        static u32 pull(void* self, f32* frames, u32 count);

        std::unique_ptr<mp3_t> mp3;
        stb_vorbis* vorbis = nullptr;
        u32 source_channels = 0;
        u32 rate = 0;
        bool mono = false;
        bool looping = false;
        // none: the file is at SAMPLE_RATE
        std::optional<resampler_t> resampler;
        std::vector<f32> interleaved;
        std::vector<f32> right;
    };
} // namespace tau::audio
