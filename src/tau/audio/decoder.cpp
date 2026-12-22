#include "tau/audio/decoder.h"

#include <algorithm>

#define DR_MP3_NO_STDIO
#define DR_MP3_FLOAT_OUTPUT
#include <dr_mp3.h>
#define STB_VORBIS_HEADER_ONLY
#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#include <stb_vorbis.c>

namespace tau::audio
{
    namespace { constexpr u32 READ_FRAMES = 512; } // namespace

    struct decoder_t::mp3_t
    { drmp3 stream = {}; };

    decoder_t::decoder_t() = default;

    decoder_t::~decoder_t()
    {
        if (mp3) { drmp3_uninit(&mp3->stream); }
        if (vorbis) { stb_vorbis_close(vorbis); }
    }

    std::unique_ptr<decoder_t> decoder_t::open(sound_format_e format, std::span<const u8> file, bool mono)
    {
        std::unique_ptr<decoder_t> out(new decoder_t());
        switch (format)
        {
        case sound_format_e::PCM16: return nullptr;
        case sound_format_e::MP3:
        {
            std::unique_ptr<mp3_t> opened = std::make_unique<mp3_t>();
            if (!drmp3_init_memory(&opened->stream, file.data(), file.size(), nullptr)) { return nullptr; }
            out->mp3 = std::move(opened);
            out->source_channels = out->mp3->stream.channels;
            out->rate = out->mp3->stream.sampleRate;
            break;
        }
        case sound_format_e::VORBIS:
        {
            int error = 0;
            if (file.size() > INT32_MAX) { return nullptr; }
            out->vorbis = stb_vorbis_open_memory(file.data(), static_cast<int>(file.size()), &error, nullptr);
            if (!out->vorbis) { return nullptr; }
            // looks for the last page, once: here, not in the mixer's first read
            stb_vorbis_stream_length_in_samples64(out->vorbis);
            const stb_vorbis_info info = stb_vorbis_get_info(out->vorbis);
            out->source_channels = static_cast<u32>(info.channels);
            out->rate = info.sample_rate;
            break;
        }
        }
        if (out->source_channels == 0 || out->source_channels > MAX_CHANNELS || out->rate < resampler_t::MIN_RATE ||
            out->rate > resampler_t::MAX_RATE)
        {
            return nullptr;
        }

        out->mono = mono && out->source_channels == 2;
        if (out->rate != SAMPLE_RATE) { out->resampler.emplace(out->source_channels, out->rate); }
        else
        {
            out->interleaved.resize(static_cast<size_t>(READ_FRAMES) * out->source_channels);
        }
        if (out->mono) { out->right.resize(READ_FRAMES); }
        return out;
    }

    u32 decoder_t::read_source(f32* frames, u32 count)
    {
        if (mp3) { return static_cast<u32>(drmp3_read_pcm_frames_f32(&mp3->stream, count, frames)); }
        return static_cast<u32>(stb_vorbis_get_samples_float_interleaved(
            vorbis, static_cast<int>(source_channels), frames, static_cast<int>(count * source_channels)));
    }

    void decoder_t::seek_source(u64 frame)
    {
        if (mp3) { drmp3_seek_to_pcm_frame(&mp3->stream, frame); }
        else if (frame == 0) { stb_vorbis_seek_start(vorbis); }
        else
        {
            stb_vorbis_seek64(vorbis, static_cast<stb_vorbis_int64>(frame));
        }
    }

    u32 decoder_t::pull(void* self, f32* frames, u32 count)
    {
        decoder_t& d = *static_cast<decoder_t*>(self);
        u32 got = 0;
        bool rewound = false;
        while (got < count)
        {
            const u32 n = d.read_source(frames + static_cast<size_t>(got) * d.source_channels, count - got);
            got += n;
            if (n > 0) { rewound = false; }
            else if (!d.looping || rewound) { break; }
            else
            {
                d.seek_source(0);
                rewound = true;
            }
        }
        return got;
    }

    u32 decoder_t::read(f32* const* out, u32 count, bool loop)
    {
        looping = loop;
        u32 done = 0;
        while (done < count)
        {
            const u32 want = std::min(count - done, READ_FRAMES);
            f32* to[MAX_CHANNELS] = {out[0] + done, nullptr};
            if (source_channels == 2) { to[1] = mono ? right.data() : out[1] + done; }

            u32 got = 0;
            if (resampler) { got = resampler->read(&pull, this, to, want); }
            else
            {
                got = pull(this, interleaved.data(), want);
                for (u32 c = 0; c < source_channels; c++)
                {
                    const f32* from = interleaved.data() + c;
                    for (u32 i = 0; i < got; i++) { to[c][i] = from[static_cast<size_t>(i) * source_channels]; }
                }
            }
            if (mono)
            {
                for (u32 i = 0; i < got; i++) { to[0][i] = (to[0][i] + right[i]) * 0.5f; }
            }
            done += got;
            if (got < want) { break; }
        }
        return done;
    }

    void decoder_t::seek(u64 frame)
    {
        seek_source(frame * rate / SAMPLE_RATE);
        if (resampler) { resampler->reset(); }
    }
} // namespace tau::audio
