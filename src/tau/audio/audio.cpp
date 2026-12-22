#include "tau/audio/audio.h"

#include "tau/assets/sound.h"
#include "tau/audio/audio_internal.h"
#include "tau/audio/mixer.h"
#include "tau/engine.h"
#include "tau/log.h"
#include "tau/options.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_timer.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>

namespace tau::audio
{
    namespace
    {
        constexpr u32 SLOT_BITS = 8;
        constexpr u32 SLOT_MASK = (1u << SLOT_BITS) - 1;
        constexpr u32 MAX_GENERATION = (1u << (32 - SLOT_BITS)) - 1;
        static_assert(SLOTS <= SLOT_MASK + 1 && MAX_VOICES < SLOTS);
        constexpr u32 BUS_COUNT = static_cast<u32>(bus_e::COUNT);
        static_assert(BUS_COUNT <= MAX_BUSES);
        // Stop, a stolen voice
        constexpr f32 QUICK_FADE = 0.03f;
        constexpr f64 STATS_SECONDS = 0.25;
        // as the world's clock
        constexpr f64 MAX_MIXED = 0.25;

        enum class slot_state_e : u8
        {
            FREE,
            LOADING,
            PLAYING,
            // until the mixer is done with it
            STOPPING,
        };

        struct slot_t
        {
            slot_state_e state = slot_state_e::FREE;
            u32 generation = 0;
            asset_t<sound_t> sound;
            play_desc_t desc;
            f32 sound_gain = 1.0f;
            bool paused = false;
            u64 frames = 0;
            // the mixer reads both until it says ended
            std::shared_ptr<sound_data_t> data;
            std::unique_ptr<decoder_t> decoder;
        };

        struct bus_t
        {
            f32 volume = 1.0f;
            f32 pitch = 1.0f;
            bool paused = false;
        };

        mixer_t g_mixer;
        mix_state_t g_wish;
        std::array<slot_t, SLOTS> g_slots;
        std::array<bus_t, BUS_COUNT> g_buses;
        u32 g_active = 0;
        // a new number for every ramp
        u32 g_ramps = 0;
        bool g_full_warned = false;

        SDL_AudioStream* g_stream = nullptr;
        // sound owed to the frame clock
        f64 g_owed = 0.0;
        bool g_capturing = false;
        std::vector<f32> g_capture;

        stats_t g_stats;
        f64 g_stats_time = 0.0;

        void SDLCALL feed(void*, SDL_AudioStream* stream, int wanted, int)
        {
            ZoneScopedN("Audio mix");
            f32 block[BLOCK * MAX_CHANNELS];
            for (int given = 0; given < wanted; given += static_cast<int>(sizeof(block)))
            {
                g_mixer.mix(block);
                SDL_PutAudioStreamData(stream, block, static_cast<int>(sizeof(block)));
            }
        }

        u32 index_of(bus_e bus) { return std::min(static_cast<u32>(bus), BUS_COUNT - 1); }

        // NaN too
        f32 not_negative(f32 value) { return value > 0.0f ? value : 0.0f; }

        ramp_t ramp(f32 target, f32 seconds) { return {not_negative(target), not_negative(seconds), ++g_ramps}; }

        // null: ended, or never one
        slot_t* find(voice_t voice)
        {
            const u32 index = voice.id & SLOT_MASK;
            if (voice.id == 0 || index >= SLOTS) { return nullptr; }
            slot_t& slot = g_slots[index];
            const bool there = slot.state == slot_state_e::LOADING || slot.state == slot_state_e::PLAYING;
            return there && slot.generation == voice.id >> SLOT_BITS ? &slot : nullptr;
        }

        u32 slot_index(const slot_t& slot) { return static_cast<u32>(&slot - g_slots.data()); }

        void write_gain(const slot_t& slot, voice_state_t& to)
        {
            // the middle as recorded, a side alone at the ends
            const f32 pan = std::clamp(slot.desc.pan, -1.0f, 1.0f);
            const f32 left = std::min(1.0f, 1.0f - pan) * slot.sound_gain;
            const f32 right = std::min(1.0f, 1.0f + pan) * slot.sound_gain;
            const bool stereo = to.channels == 2;
            to.gain[0][0] = left;
            to.gain[0][1] = 0.0f;
            to.gain[1][0] = stereo ? 0.0f : right;
            to.gain[1][1] = stereo ? right : 0.0f;
        }

        void release(slot_t& slot)
        {
            // the next voice of the sound needs none of its own
            if (slot.decoder && slot.data && !slot.data->decoder)
            {
                slot.decoder->seek(0);
                slot.data->decoder = std::move(slot.decoder);
            }
            slot.decoder.reset();
            slot.data.reset();
            slot.sound = {};
            if (slot.state == slot_state_e::PLAYING || slot.state == slot_state_e::LOADING) { g_active--; }
            slot.state = slot_state_e::FREE;
            g_wish.voices[slot_index(slot)].generation = 0;
        }

        // the sound is loaded
        void begin(slot_t& slot, const sound_t& sound)
        {
            const u32 index = slot_index(slot);
            slot.data = sound.data;
            slot.sound_gain = sound.gain;
            slot.frames = sound.frames;
            constexpr f32 MAX_START = 1e6f;
            const u64 at =
                static_cast<u64>(std::min(not_negative(slot.desc.start), MAX_START) * static_cast<f64>(SAMPLE_RATE));
            const u64 start = slot.desc.loop ? at % sound.frames : std::min(at, sound.frames);

            voice_state_t& to = g_wish.voices[index];
            const ramp_t volume = to.volume;
            const ramp_t fade = to.fade;
            to = {};
            to.volume = volume;
            to.fade = fade;
            to.generation = slot.generation;
            to.bus = static_cast<u8>(index_of(slot.desc.bus));
            to.channels = sound.channels;
            to.frames = sound.frames;
            to.start = start;
            to.loop = slot.desc.loop;
            to.fade_from = slot.desc.fade_in > 0.0f ? 0.0f : 1.0f;
            if (slot.data->format == sound_format_e::PCM16) { to.pcm = slot.data->samples.data(); }
            else
            {
                slot.decoder = std::move(slot.data->decoder);
                // a second one of the same sound at once
                if (!slot.decoder)
                {
                    slot.decoder = decoder_t::open(slot.data->format, slot.data->file, slot.data->mixed_down);
                }
                if (start > 0) { slot.decoder->seek(start); }
                to.decoder = slot.decoder.get();
            }
            write_gain(slot, to);
            g_mixer.rewind(index, start);
            g_wish.count = std::max(g_wish.count, index + 1);
            slot.state = slot_state_e::PLAYING;
        }

        void end(slot_t& slot, f32 fade_out)
        {
            if (slot.state == slot_state_e::LOADING)
            {
                release(slot);
                return;
            }
            if (slot.state != slot_state_e::PLAYING) { return; }
            voice_state_t& to = g_wish.voices[slot_index(slot)];
            to.fade = ramp(0.0f, fade_out);
            to.stop = true;
            slot.state = slot_state_e::STOPPING;
            g_active--;
        }

        f32 loudness(const slot_t& slot)
        { return slot.desc.volume * g_buses[index_of(slot.desc.bus)].volume * slot.sound_gain; }

        // room for a voice this loud
        bool make_room(f32 loud)
        {
            if (g_active < MAX_VOICES) { return true; }
            if (!g_full_warned)
            {
                g_full_warned = true;
                TAU_LOG_WARN("AUDIO", "{} sounds at once: from here on the quietest give way", MAX_VOICES);
            }
            slot_t* quietest = nullptr;
            for (slot_t& slot : g_slots)
            {
                const bool one_shot = slot.state == slot_state_e::PLAYING && !slot.desc.loop &&
                                      (slot.desc.bus == bus_e::EFFECTS || slot.desc.bus == bus_e::AMBIENT);
                if (one_shot && (!quietest || loudness(slot) < loudness(*quietest))) { quietest = &slot; }
            }
            if (!quietest || loudness(*quietest) > loud) { return false; }
            end(*quietest, QUICK_FADE);
            return true;
        }

        // a sound that waits for its load stays
        void asset_roots(std::vector<asset_handle_t>& out)
        {
            for (const slot_t& slot : g_slots)
            {
                if (slot.state == slot_state_e::LOADING) { out.push_back(slot.sound); }
            }
        }

        void write_buses(const world_t& world)
        {
            const auto heard = [](f32 slider) { return slider * slider; };
            const audio_settings_t& player = options::get<audio_settings_t>();
            const f32 volumes[BUS_COUNT] = {player.master,  player.music, player.effects,
                                            player.ambient, player.voice, player.ui};
            for (u32 b = 0; b < BUS_COUNT; b++) { g_wish.buses[b].gain = heard(std::clamp(volumes[b], 0.0f, 1.0f)); }

            const bool held = world.simulating() && world.time_scale() == 0.0f;
            const bus_t& master = g_buses[0];
            for (slot_t& slot : g_slots)
            {
                if (slot.state != slot_state_e::PLAYING && slot.state != slot_state_e::STOPPING) { continue; }
                const bus_t& bus = g_buses[index_of(slot.desc.bus)];
                voice_state_t& to = g_wish.voices[slot_index(slot)];
                const bool paused =
                    slot.paused || bus.paused || master.paused || (held && follows_game_time(slot.desc.bus));
                // a paused one that is stopped never sounds again
                to.paused = paused || (slot.state == slot_state_e::STOPPING && to.paused);
                to.pitch = slot.desc.pitch * master.pitch * (slot.desc.bus == bus_e::MASTER ? 1.0f : bus.pitch);
            }
        }

        void update_stats(f64 real_dt)
        {
            g_stats_time += real_dt;
            if (g_stats_time < STATS_SECONDS) { return; }
            g_stats_time = 0.0;
            const mixer_t::load_t load = g_mixer.take_load();
            const f64 seconds = static_cast<f64>(load.blocks) * BLOCK / SAMPLE_RATE;
            g_stats.voices = g_active;
            g_stats.sounding = load.voices;
            g_stats.load_ms = seconds > 0.0 ? static_cast<f32>(static_cast<f64>(load.ns) * 1e-6 / seconds) : 0.0f;
            g_stats.worst_block_ms = static_cast<f32>(static_cast<f64>(load.worst_ns) * 1e-6);
            g_stats.peak = load.peak;
            g_stats.device = g_stream != nullptr;
        }

        void open_device()
        {
            const u64 start = SDL_GetTicksNS();
            // the name in the system's volume mixer
            SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_NAME_STRING, engine::get_game_name().c_str());
            SDL_SetHint(SDL_HINT_AUDIO_DEVICE_STREAM_ROLE, "Game");
            // 10.7 ms: half of SDL's own choice
            SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, "512");
            if (!SDL_InitSubSystem(SDL_INIT_AUDIO))
            {
                TAU_LOG_WARN("AUDIO", "No sound: {}", SDL_GetError());
                return;
            }
            const SDL_AudioSpec spec = {SDL_AUDIO_F32, static_cast<int>(MAX_CHANNELS), static_cast<int>(SAMPLE_RATE)};
            g_stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, &feed, nullptr);
            if (!g_stream || !SDL_ResumeAudioStreamDevice(g_stream))
            {
                TAU_LOG_WARN("AUDIO", "No sound: {}", SDL_GetError());
                SDL_DestroyAudioStream(g_stream);
                g_stream = nullptr;
                return;
            }
            const char* driver = SDL_GetCurrentAudioDriver();
            TAU_LOG_INFO("AUDIO", "Opened the default device over {} in {:.1f} ms", driver ? driver : "?",
                         static_cast<f64>(SDL_GetTicksNS() - start) * 1e-6);
        }
    } // namespace

    bool follows_game_time(bus_e bus) { return bus == bus_e::EFFECTS || bus == bus_e::AMBIENT || bus == bus_e::VOICE; }

    voice_t play(asset_t<sound_t> sound, const play_desc_t& desc)
    {
        const asset_state_e state = assets::state(sound);
        if (state == asset_state_e::NONE || state == asset_state_e::FAILED) { return {}; }
        if (!make_room(desc.volume * g_buses[index_of(desc.bus)].volume)) { return {}; }

        const auto free = std::find_if(g_slots.begin(), g_slots.end(),
                                       [](const slot_t& slot) { return slot.state == slot_state_e::FREE; });
        // all of them fading out
        if (free == g_slots.end()) { return {}; }

        slot_t& slot = *free;
        const u32 index = slot_index(slot);
        slot.generation = slot.generation == MAX_GENERATION ? 1 : slot.generation + 1;
        slot.sound = sound;
        slot.desc = desc;
        slot.paused = false;
        slot.sound_gain = 1.0f;
        slot.state = slot_state_e::LOADING;
        g_active++;
        g_wish.voices[index].volume = ramp(desc.volume, 0.0f);
        g_wish.voices[index].fade = ramp(1.0f, desc.fade_in);
        if (const sound_t* loaded = assets::get(sound)) { begin(slot, *loaded); }
        return {slot.generation << SLOT_BITS | index};
    }

    voice_t crossfade(voice_t from, asset_t<sound_t> to, f32 seconds, const play_desc_t& desc)
    {
        stop(from, seconds);
        play_desc_t next = desc;
        next.fade_in = seconds;
        return play(to, next);
    }

    void stop(voice_t voice, f32 fade_out)
    {
        if (slot_t* slot = find(voice)) { end(*slot, fade_out); }
    }

    void stop(bus_e bus, f32 fade_out)
    {
        for (slot_t& slot : g_slots)
        {
            if (bus == bus_e::MASTER || slot.desc.bus == bus) { end(slot, fade_out); }
        }
    }

    bool is_playing(voice_t voice) { return find(voice) != nullptr; }

    f32 position(voice_t voice)
    {
        const slot_t* slot = find(voice);
        if (!slot) { return 0.0f; }
        if (slot->state == slot_state_e::LOADING) { return slot->desc.start; }
        const u64 played = g_mixer.played(slot_index(*slot));
        // past the end: rounds before this one, also of a loop just turned off
        const u64 frame = played > slot->frames ? played % slot->frames : played;
        return static_cast<f32>(static_cast<f64>(frame) / SAMPLE_RATE);
    }

    void set_volume(voice_t voice, f32 volume, f32 seconds)
    {
        slot_t* slot = find(voice);
        if (!slot || (slot->desc.volume == volume && seconds == 0.0f)) { return; }
        slot->desc.volume = volume;
        g_wish.voices[slot_index(*slot)].volume = ramp(volume, seconds);
    }

    void set_pitch(voice_t voice, f32 pitch)
    {
        if (slot_t* slot = find(voice)) { slot->desc.pitch = pitch; }
    }

    void set_pan(voice_t voice, f32 pan)
    {
        slot_t* slot = find(voice);
        if (!slot || slot->desc.pan == pan) { return; }
        slot->desc.pan = pan;
        if (slot->state == slot_state_e::PLAYING) { write_gain(*slot, g_wish.voices[slot_index(*slot)]); }
    }

    void set_loop(voice_t voice, bool loop)
    {
        slot_t* slot = find(voice);
        if (!slot) { return; }
        slot->desc.loop = loop;
        if (slot->state == slot_state_e::PLAYING) { g_wish.voices[slot_index(*slot)].loop = loop; }
    }

    void set_paused(voice_t voice, bool paused)
    {
        if (slot_t* slot = find(voice)) { slot->paused = paused; }
    }

    void set_volume(bus_e bus, f32 volume, f32 seconds)
    {
        const u32 b = index_of(bus);
        if (g_buses[b].volume == volume && seconds == 0.0f) { return; }
        g_buses[b].volume = volume;
        g_wish.buses[b].volume = ramp(volume, seconds);
    }

    void set_pitch(bus_e bus, f32 pitch) { g_buses[index_of(bus)].pitch = pitch; }
    void set_paused(bus_e bus, bool paused) { g_buses[index_of(bus)].paused = paused; }
    f32 volume(bus_e bus) { return g_buses[index_of(bus)].volume; }
    bool is_paused(bus_e bus) { return g_buses[index_of(bus)].paused; }

    const stats_t& stats() { return g_stats; }

    void begin_capture()
    {
        g_capturing = true;
        g_capture.clear();
    }

    std::vector<f32> end_capture()
    {
        g_capturing = false;
        return std::exchange(g_capture, {});
    }

    namespace detail
    {
        void init(bool device)
        {
            assets::add_roots(&asset_roots);
            if (device) { open_device(); }
        }

        void shutdown()
        {
            // waits for a running feed
            SDL_DestroyAudioStream(std::exchange(g_stream, nullptr));
            for (slot_t& slot : g_slots)
            {
                if (slot.state != slot_state_e::FREE) { release(slot); }
            }
            g_capture = {};
        }

        void begin_play()
        {
            end_play();
            g_full_warned = false;
        }

        void end_play()
        {
            stop(bus_e::MASTER, QUICK_FADE);
            for (u32 b = 0; b < BUS_COUNT; b++)
            {
                g_buses[b] = {};
                g_wish.buses[b].volume = ramp(1.0f, 0.0f);
            }
        }

        void update(const world_t& world, f64 real_dt)
        {
            for (u32 i = 0; i < g_wish.count; i++)
            {
                slot_t& slot = g_slots[i];
                const bool heard = slot.state == slot_state_e::PLAYING || slot.state == slot_state_e::STOPPING;
                if (heard && g_mixer.ended(i, slot.generation)) { release(slot); }
            }
            u32 count = 0;
            for (u32 i = 0; i < SLOTS; i++)
            {
                slot_t& slot = g_slots[i];
                if (slot.state == slot_state_e::LOADING)
                {
                    const asset_state_e state = assets::state(slot.sound);
                    if (const sound_t* loaded = assets::get(slot.sound)) { begin(slot, *loaded); }
                    else if (state == asset_state_e::NONE || state == asset_state_e::FAILED) { release(slot); }
                }
                if (slot.state != slot_state_e::FREE) { count = i + 1; }
            }
            g_wish.count = count;
            write_buses(world);
            g_mixer.publish(g_wish);

            if (!g_stream)
            {
                g_owed += std::min(real_dt, MAX_MIXED) * SAMPLE_RATE;
                for (; g_owed >= BLOCK; g_owed -= BLOCK)
                {
                    f32 block[BLOCK * MAX_CHANNELS];
                    g_mixer.mix(block);
                    if (g_capturing) { g_capture.insert(g_capture.end(), std::begin(block), std::end(block)); }
                }
            }
            update_stats(real_dt);
        }
    } // namespace detail
} // namespace tau::audio

namespace tau::reflection
{
    void reflect_audio(types_t& types)
    {
        using settings_t = audio::audio_settings_t;
        enumeration<audio::bus_e>(types);
        options_type<settings_t>(types, label("Audio"))
            .field<&settings_t::master>(range(0.0, 1.0))
            .field<&settings_t::music>(range(0.0, 1.0))
            .field<&settings_t::effects>(range(0.0, 1.0))
            .field<&settings_t::ambient>(range(0.0, 1.0))
            .field<&settings_t::voice>(range(0.0, 1.0))
            .field<&settings_t::ui>(range(0.0, 1.0));
    }
} // namespace tau::reflection
