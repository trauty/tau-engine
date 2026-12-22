#include "sound_cooker.h"

#include "tau/assets/sound_format.h"
#include "tau/audio/decoder.h"
#include "tau/audio/resampler.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#define DR_WAV_NO_STDIO
#include <dr_wav.h>

namespace tau::cooker::sound
{
    namespace
    {
        constexpr f64 AUTO_DECODED_SECONDS = 10.0;
        constexpr f64 LONG_WAV_SECONDS = 30.0;

        // samples at audio::SAMPLE_RATE, a channel each
        struct decoded_t
        {
            u32 channels = 0;
            u32 rate = 0;
            std::vector<f32> samples[audio::MAX_CHANNELS];

            u64 frames() const { return samples[0].size(); }
        };

        struct cursor_t
        {
            std::span<const f32> frames;
            u32 channels = 0;
            u64 at = 0;

            static u32 pull(void* self, f32* out, u32 count)
            {
                cursor_t& c = *static_cast<cursor_t*>(self);
                const u32 n = static_cast<u32>(std::min<u64>(count, c.frames.size() / c.channels - c.at));
                std::copy_n(c.frames.begin() + static_cast<ptrdiff_t>(c.at * c.channels),
                            static_cast<size_t>(n) * c.channels, out);
                c.at += n;
                return n;
            }
        };

        // read(out, count) until it gives fewer
        template <typename F>
        void read_all(decoded_t& out, u64 expected, F&& read)
        {
            constexpr u32 CHUNK = 4096;
            for (u32 c = 0; c < out.channels; c++) { out.samples[c].reserve(expected + CHUNK); }
            u64 done = 0;
            while (true)
            {
                f32* to[audio::MAX_CHANNELS] = {};
                for (u32 c = 0; c < out.channels; c++)
                {
                    out.samples[c].resize(done + CHUNK);
                    to[c] = out.samples[c].data() + done;
                }
                const u32 got = read(to, CHUNK);
                done += got;
                if (got < CHUNK) { break; }
            }
            for (u32 c = 0; c < out.channels; c++) { out.samples[c].resize(done); }
        }

        bool channels_ok(u32 channels, const std::string& path)
        {
            if (channels == 1 || channels == 2) { return true; }
            TAU_LOG_ERROR("SOUND", "{}: {} channels, a sound has one or two", path, channels);
            return false;
        }

        bool rate_ok(u32 rate, const std::string& path)
        {
            if (rate >= audio::resampler_t::MIN_RATE && rate <= audio::resampler_t::MAX_RATE) { return true; }
            TAU_LOG_ERROR("SOUND", "{}: {} Hz, sounds have {} to {}", path, rate, audio::resampler_t::MIN_RATE,
                          audio::resampler_t::MAX_RATE);
            return false;
        }

        std::optional<decoded_t> decode_wav(const std::string& path, std::span<const u8> file)
        {
            drwav wav;
            if (!drwav_init_memory(&wav, file.data(), file.size(), nullptr))
            {
                TAU_LOG_ERROR("SOUND", "{} is not a wav this reads", path);
                return std::nullopt;
            }
            decoded_t out{.channels = wav.channels, .rate = wav.sampleRate};
            std::vector<f32> frames;
            const bool ok = channels_ok(out.channels, path) && rate_ok(out.rate, path);
            if (ok)
            {
                // the header's count may be a lie
                const u64 most = std::min<u64>(wav.totalPCMFrameCount, file.size());
                frames.resize(most * out.channels);
                const u64 got = drwav_read_pcm_frames_f32(&wav, most, frames.data());
                frames.resize(got * out.channels);
            }
            drwav_uninit(&wav);
            if (!ok) { return std::nullopt; }

            cursor_t cursor{.frames = frames, .channels = out.channels};
            const u64 count = frames.size() / out.channels;
            if (out.rate == audio::SAMPLE_RATE)
            {
                read_all(out, count,
                         [&](f32* const* to, u32 want)
                         {
                             const u32 n = static_cast<u32>(std::min<u64>(want, count - cursor.at));
                             for (u32 i = 0; i < n; i++)
                             {
                                 for (u32 c = 0; c < out.channels; c++)
                                 {
                                     to[c][i] = frames[(cursor.at + i) * out.channels + c];
                                 }
                             }
                             cursor.at += n;
                             return n;
                         });
                return out;
            }
            audio::resampler_t resampler(out.channels, out.rate);
            read_all(out, count * audio::SAMPLE_RATE / out.rate,
                     [&](f32* const* to, u32 want) { return resampler.read(&cursor_t::pull, &cursor, to, want); });
            return out;
        }

        std::optional<decoded_t> decode_file(const std::string& path, audio::sound_format_e format,
                                             std::span<const u8> file)
        {
            const std::unique_ptr<audio::decoder_t> decoder = audio::decoder_t::open(format, file);
            if (!decoder)
            {
                TAU_LOG_ERROR("SOUND", "{} is not an {} with one or two channels", path,
                              format == audio::sound_format_e::MP3 ? "mp3" : "ogg (Vorbis)");
                return std::nullopt;
            }
            decoded_t out{.channels = decoder->channels(), .rate = decoder->source_rate()};
            read_all(out, 0, [&](f32* const* to, u32 want) { return decoder->read(to, want, false); });
            return out;
        }

        std::vector<i16> to_pcm(decoded_t& decoded, const std::string& path)
        {
            const u64 frames = decoded.frames();
            std::vector<i16> out(frames * decoded.channels);
            u64 clipped = 0;
            for (u32 c = 0; c < decoded.channels; c++)
            {
                const std::vector<f32>& from = decoded.samples[c];
                for (u64 i = 0; i < frames; i++)
                {
                    const f32 scaled = std::nearbyint(from[i] * 32768.0f);
                    clipped += scaled > 32768.0f || scaled < -32768.0f ? 1 : 0;
                    out[i * decoded.channels + c] = static_cast<i16>(std::clamp(scaled, -32768.0f, 32767.0f));
                }
            }
            if (clipped > 0)
            {
                TAU_LOG_WARN("SOUND", "{}: {} samples are louder than 16 bits hold and clip", path, clipped);
            }
            return out;
        }

        std::string extension_of(const std::string& path)
        {
            std::string ext = std::filesystem::path(path).extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return ext;
        }
    } // namespace

    bool cook_sound(const std::string& input_path, const std::string& output_path, const sound_import_t& settings)
    {
        const std::optional<std::string> text = os::read_file(input_path);
        if (!text)
        {
            TAU_LOG_ERROR("SOUND", "Could not read {}", input_path);
            return false;
        }
        const std::span<const u8> file(reinterpret_cast<const u8*>(text->data()), text->size());

        const std::string ext = extension_of(input_path);
        audio::sound_format_e format = audio::sound_format_e::PCM16;
        if (ext == ".mp3") { format = audio::sound_format_e::MP3; }
        if (ext == ".ogg") { format = audio::sound_format_e::VORBIS; }
        const bool wav = format == audio::sound_format_e::PCM16;

        std::optional<decoded_t> decoded = wav ? decode_wav(input_path, file) : decode_file(input_path, format, file);
        if (!decoded) { return false; }
        if (decoded->frames() == 0)
        {
            TAU_LOG_ERROR("SOUND", "{} has no sound in it", input_path);
            return false;
        }

        const f64 seconds = static_cast<f64>(decoded->frames()) / audio::SAMPLE_RATE;
        const bool keep_file = !wav && (settings.storage == sound_storage_e::COMPRESSED ||
                                        (settings.storage == sound_storage_e::AUTO && seconds > AUTO_DECODED_SECONDS));
        const bool mix_down = settings.mono && decoded->channels == 2;

        sound_header_t header;
        header.format = static_cast<u8>(keep_file ? format : audio::sound_format_e::PCM16);
        header.channels = mix_down ? 1 : static_cast<u8>(decoded->channels);
        header.mixed_down = mix_down && keep_file ? 1 : 0;
        header.rate = decoded->rate;
        header.frames = decoded->frames();
        header.gain = std::pow(10.0f, settings.gain / 20.0f);

        byte_writer_t out;
        if (keep_file)
        {
            header.size = file.size();
            out.write(header);
            out.put(file);
        }
        else
        {
            if (mix_down)
            {
                for (u64 i = 0; i < decoded->frames(); i++)
                {
                    decoded->samples[0][i] = (decoded->samples[0][i] + decoded->samples[1][i]) * 0.5f;
                }
                decoded->channels = 1;
            }
            const std::vector<i16> samples = to_pcm(*decoded, input_path);
            header.size = samples.size() * sizeof(i16);
            out.write(header);
            out.array(samples);
            if (wav && seconds > LONG_WAV_SECONDS)
            {
                TAU_LOG_WARN("SOUND", "{}: {:.0f} s of samples, {:.1f} MB in memory; an ogg or mp3 stays compressed",
                             input_path, seconds, static_cast<f64>(header.size) / (1024.0 * 1024.0));
            }
        }
        return os::write_file_atomic(output_path, out.data);
    }

    u64 working_set(const std::string& input_path)
    {
        std::error_code ec;
        const u64 size = std::filesystem::file_size(input_path, ec);
        if (ec) { return 0; }
        // floats twice over; an mp3 or ogg holds about a tenth of its samples
        return extension_of(input_path) == ".wav" ? size * 6 : size * 60;
    }
} // namespace tau::cooker::sound
