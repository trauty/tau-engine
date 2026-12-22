#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <vector>

namespace tau { struct sound_t; }

// sounds over buses to the speakers. A thread of its own mixes them at 48 kHz: a long frame never cuts a sound, and
// what one frame starts and changes is heard together. Everything here is for the game's thread
namespace tau::audio
{
    enum class bus_e : u8
    {
        // over all others
        MASTER,
        MUSIC,
        EFFECTS,
        AMBIENT,
        VOICE,
        UI,
        COUNT,
    };
    // EFFECTS, AMBIENT and VOICE belong to the game's world: a time scale of 0 holds them, MUSIC and UI go on
    TAU_ENGINE_API bool follows_game_time(bus_e bus);

    // the player's volumes, in the options (options.h): sliders from 0 to 1, squared (half: -12 dB, about half as loud)
    struct audio_settings_t
    {
        f32 master = 1.0f;
        f32 music = 1.0f;
        f32 effects = 1.0f;
        f32 ambient = 1.0f;
        f32 voice = 1.0f;
        f32 ui = 1.0f;
        bool operator==(const audio_settings_t&) const = default;
    };

    // one playing sound; once it ended, calls on it do nothing
    struct voice_t
    {
        u32 id = 0;
        explicit operator bool() const { return id != 0; }
        bool operator==(const voice_t&) const = default;
    };

    struct play_desc_t
    {
        bus_e bus = bus_e::EFFECTS;
        // a factor: 1 as recorded, 0.5 is 6 dB less
        f32 volume = 1.0f;
        // 1/64 to 4, 2 an octave up and twice as fast
        f32 pitch = 1.0f;
        // -1 left, 1 right
        f32 pan = 0.0f;
        bool loop = false;
        // seconds
        f32 fade_in = 0.0f;
        // seconds into the sound; far into an mp3 costs milliseconds
        f32 start = 0.0f;
    };

    // heard with this frame; a sound still loading starts when it is there. At most MAX_VOICES: then the quietest
    // one-shot of EFFECTS or AMBIENT ends for a louder one, or this one is not played (an empty voice)
    constexpr u32 MAX_VOICES = 128;
    TAU_ENGINE_API voice_t play(asset_t<sound_t> sound, const play_desc_t& desc = {});
    // fades out from, fades in the sound over the same seconds, as loud together as one alone
    TAU_ENGINE_API voice_t crossfade(voice_t from, asset_t<sound_t> to, f32 seconds, const play_desc_t& desc = {});

    TAU_ENGINE_API void stop(voice_t voice, f32 fade_out = 0.0f);
    // every sound on the bus, MASTER: all
    TAU_ENGINE_API void stop(bus_e bus, f32 fade_out = 0.0f);

    // until its end, or stop(); also while it waits for its load or is paused
    TAU_ENGINE_API bool is_playing(voice_t voice);
    // seconds into the sound
    TAU_ENGINE_API f32 position(voice_t voice);

    // over seconds, linear
    TAU_ENGINE_API void set_volume(voice_t voice, f32 volume, f32 seconds = 0.0f);
    TAU_ENGINE_API void set_pitch(voice_t voice, f32 pitch);
    TAU_ENGINE_API void set_pan(voice_t voice, f32 pan);
    // off: it ends with the round it is in
    TAU_ENGINE_API void set_loop(voice_t voice, bool loop);
    TAU_ENGINE_API void set_paused(voice_t voice, bool paused);

    // the game's mix (quieter music under a voice), beside the player's volumes; as new at every Play
    TAU_ENGINE_API void set_volume(bus_e bus, f32 volume, f32 seconds = 0.0f);
    TAU_ENGINE_API void set_pitch(bus_e bus, f32 pitch);
    TAU_ENGINE_API void set_paused(bus_e bus, bool paused);
    TAU_ENGINE_API f32 volume(bus_e bus);
    TAU_ENGINE_API bool is_paused(bus_e bus);

    struct stats_t
    {
        // playing, and of those not silent
        u32 voices = 0;
        u32 sounding = 0;
        // the mixing thread's work per second of sound, and its longest block (5.3 ms of sound)
        f32 load_ms = 0.0f;
        f32 worst_block_ms = 0.0f;
        // the loudest sample, 1 the limit
        f32 peak = 0.0f;
        // false: no device, or a run without one
        bool device = false;
    };
    // over the last quarter second
    TAU_ENGINE_API const stats_t& stats();

    // without a device (engine_config_t::audio off, headless) the engine mixes by the frame clock, nothing is heard:
    // what it mixes from here on, interleaved stereo at 48 kHz
    TAU_ENGINE_API void begin_capture();
    TAU_ENGINE_API std::vector<f32> end_capture();
} // namespace tau::audio
