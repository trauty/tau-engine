#include "tau/assets/sound.h"

#include "tau/assets/sound_format.h"
#include "tau/bytes.h"
#include "tau/log.h"

namespace tau
{
    std::optional<sound_t> asset_loader_t<sound_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const sound_header_t header = in.read<sound_header_t>();
        if (!in.ok || header.magic != TAU_SOUND_MAGIC || header.version != TAU_SOUND_VERSION)
        {
            TAU_LOG_ERROR("SOUND", "Missing, invalid or outdated sound, recook: {}", path);
            return std::nullopt;
        }

        sound_t sound;
        sound.channels = header.channels;
        sound.source_rate = header.rate;
        sound.frames = header.frames;
        sound.gain = header.gain;
        sound.data = std::make_shared<sound_data_t>();
        sound_data_t& data = *sound.data;
        data.format = static_cast<audio::sound_format_e>(header.format);
        data.mixed_down = header.mixed_down != 0;

        const bool channels_ok = header.channels == 1 || header.channels == 2;
        bool ok = channels_ok && header.frames > 0;
        if (ok && data.format == audio::sound_format_e::PCM16)
        {
            // frames is the file's word: the size settles it before anything is allocated
            ok = header.size % (sizeof(i16) * header.channels) == 0 &&
                 header.frames == header.size / (sizeof(i16) * header.channels);
            if (ok) { data.samples = in.array<i16>(header.size / sizeof(i16)); }
        }
        else if (ok)
        {
            data.file = in.array<u8>(header.size);
            data.decoder = in.ok ? audio::decoder_t::open(data.format, data.file, data.mixed_down) : nullptr;
            ok = data.decoder && data.decoder->channels() == header.channels;
        }
        if (!ok || !in.ok)
        {
            TAU_LOG_ERROR("SOUND", "Damaged sound: {}", path);
            return std::nullopt;
        }
        return sound;
    }
} // namespace tau
