#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/entity.h"
#include "tau/math.h"

#include <string>
#include <string_view>
#include <vector>

namespace tau { struct sound_t; }

// sounds over buses to the speakers. A thread of its own mixes them at 48 kHz: a long frame never cuts a sound, and
// what one frame starts and changes is heard together. Everything here is for the game's thread
namespace tau::audio
{
    // the bus over all others. The others are the project's mixer's (buses.h), by their names
    constexpr std::string_view MASTER = "Master";

    struct player_volume_t
    {
        std::string bus;
        f32 volume = 1.0f;
        bool operator==(const player_volume_t&) const = default;
    };

    // the player's volumes, in the options (options.h): sliders from 0 to 1, squared (half: -12 dB, about half as loud)
    struct audio_settings_t
    {
        // the buses at 1 need no entry
        std::vector<player_volume_t> volumes;
        // sounds go on while another window has the focus
        bool in_background = true;

        TAU_ENGINE_API f32 volume(std::string_view bus) const;
        TAU_ENGINE_API void set_volume(std::string_view bus, f32 volume);
        bool operator==(const audio_settings_t&) const = default;
    };

    // one playing sound; once it ended, calls on it do nothing
    struct voice_t
    {
        u32 id = 0;
        explicit operator bool() const { return id != 0; }
        bool operator==(const voice_t&) const = default;
    };

    // where a sound comes from: a point, or an entity it follows as the frame shows it. Once the entity is gone a loop
    // ends and any other sound plays out where it was
    struct place_t
    {
        vec3 point;
        entity_ref_t entity;
        bool set = false;

        place_t() = default;
        place_t(const vec3& at) : point(at), set(true) {}
        place_t(entity_ref_t follow) : entity(follow), set(true) {}
    };

    struct play_desc_t
    {
        // by its name in the mixer, read by the call; empty: the mixer's default one
        std::string_view bus;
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

        // none: the same wherever the listener is (the active camera, or an audio_listener_t); with one pan is unused.
        // Also heard through view links, two in a row at most, as far away and from where it seems to be there
        place_t at;
        // metres: at full volume up to radius and all around the listener inside it, half as much (6 dB) at each
        // doubling from there, silent from range
        f32 radius = 1.0f;
        f32 range = 50.0f;
    };

    // heard with this frame; a sound still loading starts when it is there. Out of range it takes no mixing and is
    // where it would have been when it comes back (a long mp3 or ogg loop where it was). Past MAX_MIXED the quietest on
    // buses that give way do the same; past MAX_VOICES nothing more is played (an empty voice)
    constexpr u32 MAX_VOICES = 1024;
    constexpr u32 MAX_MIXED = 128;
    TAU_ENGINE_API voice_t play(asset_t<sound_t> sound, const play_desc_t& desc = {});
    // fades out from, fades in the sound over the same seconds, as loud together as one alone
    TAU_ENGINE_API voice_t crossfade(voice_t from, asset_t<sound_t> to, f32 seconds, const play_desc_t& desc = {});

    TAU_ENGINE_API void stop(voice_t voice, f32 fade_out = 0.0f);
    // every sound on the bus and on those that go into it
    TAU_ENGINE_API void stop(std::string_view bus, f32 fade_out = 0.0f);

    // until its end, or stop(); also while it waits for its load, is paused or out of range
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
    TAU_ENGINE_API void set_place(voice_t voice, const place_t& at);
    TAU_ENGINE_API void set_range(voice_t voice, f32 radius, f32 range);

    // the game's changes to the mix (quieter music under a voice), times the mixer's and the player's volumes; as new
    // at every Play
    TAU_ENGINE_API void set_volume(std::string_view bus, f32 volume, f32 seconds = 0.0f);
    TAU_ENGINE_API void set_pitch(std::string_view bus, f32 pitch);
    TAU_ENGINE_API void set_paused(std::string_view bus, bool paused);
    TAU_ENGINE_API f32 volume(std::string_view bus);
    TAU_ENGINE_API bool is_paused(std::string_view bus);

    struct stats_t
    {
        // playing, mixed, and of those not silent
        u32 voices = 0;
        u32 mixed = 0;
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
