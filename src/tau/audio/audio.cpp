#include "tau/audio/audio.h"

#include "tau/assets/data.h"
#include "tau/assets/sound.h"
#include "tau/audio/audio_internal.h"
#include "tau/audio/buses.h"
#include "tau/audio/links.h"
#include "tau/audio/mixer.h"
#include "tau/components/audio.h"
#include "tau/components/transform.h"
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
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_timer.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau::audio
{
    namespace
    {
        constexpr u32 INDEX_BITS = 10;
        constexpr u32 INDEX_MASK = (1u << INDEX_BITS) - 1;
        constexpr u32 MAX_GENERATION = (1u << (32 - INDEX_BITS)) - 1;
        static_assert(MAX_VOICES <= INDEX_MASK + 1 && MAX_MIXED < SLOTS);
        constexpr u32 NONE = ~0u;
        // Stop, a voice that gives way
        constexpr f32 QUICK_FADE = 0.03f;
        constexpr f64 STATS_SECONDS = 0.25;
        // as the world's clock
        constexpr f64 MAX_MIXED_TIME = 0.25;
        constexpr f32 MAX_START = 1e6f;

        constexpr f32 QUARTER_PI = 0.78539816339f;
        constexpr f32 HALF_POWER = 0.70710678118f;
        // a sound at the side: the other ear gets 16 dB less, not nothing
        constexpr f32 SIDE = 0.8f;
        constexpr f32 MIN_RADIUS = 0.01f;
        constexpr f32 MAX_RADIUS = 1e6f;
        constexpr f32 MAX_VOLUME = 1000.0f;
        // a voice being mixed stays a little past its range, and ahead of others a little louder
        constexpr f32 STAY_RANGE = 1.1f;
        constexpr f32 STAY_LOUDER = 1.25f;
        // less of a sound ends without a fade
        constexpr f32 HEARD = 1e-3f;

        enum class state_e : u8
        {
            FREE,
            LOADING,
            PLAYING,
            // fades out, its handle has ended
            STOPPING,
        };

        // a value on its way, as the mixer moves it
        struct level_t
        {
            f32 from = 1.0f;
            f32 target = 1.0f;
            f32 seconds = 0.0f;
            // the mixer's block
            u64 start = 0;

            f32 passed(u64 now) const { return static_cast<f32>(now - start) * BLOCK / static_cast<f32>(SAMPLE_RATE); }
            f32 at(u64 now) const
            {
                const f32 t = passed(now);
                return t < seconds ? from + (target - from) * (t / seconds) : target;
            }
        };

        struct playing_t
        {
            state_e state = state_e::FREE;
            u32 generation = 0;
            asset_t<sound_t> sound;
            // without its bus' name
            play_desc_t desc;
            u32 bus = 0;
            bool paused = false;
            level_t volume;
            level_t fade;

            // of the sound, once loaded
            std::shared_ptr<sound_data_t> data;
            f32 sound_gain = 1.0f;
            u32 channels = 0;
            u64 frames = 0;

            // the mixer's; NONE: it rests
            u32 slot = NONE;
            // resting: its frame, at this block of the mixer
            f64 frame = 0.0;
            u64 clock = 0;
            // it was heard before: comes back softly
            bool resumes = false;
            // its decoder is not at frame yet
            bool seek = false;
            // an mp3 / ogg loop's while it rests, and the slot that is not done with it yet
            std::unique_ptr<decoder_t> decoder;
            u32 lent = NONE;

            // this frame's: where it is, how much of it reaches the listener
            vec3 point;
            f32 reach = 0.0f;
            f32 gain[MAX_CHANNELS][MAX_CHANNELS] = {};

            bool compressed() const { return data->format != sound_format_e::PCM16; }
        };

        // what the mixer reads until it says ended
        struct slot_t
        {
            u32 generation = 0;
            // whose, 0 once nobody waits for it
            voice_t voice;
            std::shared_ptr<sound_data_t> data;
            std::unique_ptr<decoder_t> decoder;
        };

        // what the game changed, beside the mixer's own
        struct bus_t
        {
            f32 volume = 1.0f;
            f32 pitch = 1.0f;
            bool paused = false;

            // this frame's, those it goes into included
            f32 loud = 1.0f;
            f32 all_pitch = 1.0f;
            bool held = false;
        };

        // indices handed out and taken back, the ones in use side by side
        template <u32 N>
        struct pool_t
        {
            std::array<u16, N> order;
            std::array<u16, N> place;
            u32 used = 0;

            pool_t()
            {
                for (u32 i = 0; i < N; i++) { order[i] = place[i] = static_cast<u16>(i); }
            }
            u32 take() { return used < N ? order[used++] : NONE; }
            // the last one in use takes its place: loops over them go backwards
            void give(u32 index)
            {
                const u32 at = place[index];
                const u16 last = order[--used];
                order[at] = last;
                order[used] = static_cast<u16>(index);
                place[last] = static_cast<u16>(at);
                place[index] = static_cast<u16>(used);
            }
        };

        mixer_t g_mixer;
        mix_state_t g_wish;
        std::array<playing_t, MAX_VOICES> g_voices;
        pool_t<MAX_VOICES> g_playing;
        std::array<slot_t, SLOTS> g_slots;
        pool_t<SLOTS> g_mixed;
        bus_layout_t g_layout = []
        {
            std::vector<std::string> none;
            return make_layout({}, none);
        }();
        std::array<bus_t, MAX_BUSES> g_buses;
        // null: only the master
        asset_t<data_asset_t> g_mixer_asset;
        u32 g_mixer_version = 0;
        // names no bus has, warned about
        std::vector<std::string> g_unknown;
        // a new number for every ramp
        u32 g_ramps = 0;
        bool g_full_warned = false;
        bool g_muted = false;

        // the voices that want a slot this frame, by how loud they are
        std::array<std::pair<f32, u16>, MAX_VOICES> g_wanting;

        struct audition_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            asset_handle_t sound;
            voice_t voice;
            detail::listener_t listener;
            bool wanted = false;
        };
        audition_t g_audition;

        ways_t g_ways;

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

        // NaN too
        f32 not_negative(f32 value) { return value > 0.0f ? value : 0.0f; }
        // a factor the mixer can take
        f32 volume_of(f32 value) { return std::min(not_negative(value), MAX_VOLUME); }

        level_t level(f32 from, f32 target, f32 seconds)
        { return {volume_of(from), volume_of(target), not_negative(seconds), g_mixer.blocks()}; }

        // the rest of its way for the mixer
        ramp_t ramp(const level_t& level)
        {
            const u64 now = g_mixer.blocks();
            return {level.at(now), level.target, not_negative(level.seconds - level.passed(now)), ++g_ramps};
        }

        u32 index_of(const playing_t& v) { return static_cast<u32>(&v - g_voices.data()); }
        voice_t handle_of(const playing_t& v) { return {v.generation << INDEX_BITS | index_of(v)}; }

        playing_t* find_any(voice_t voice)
        {
            const u32 index = voice.id & INDEX_MASK;
            if (voice.id == 0 || index >= MAX_VOICES) { return nullptr; }
            playing_t& v = g_voices[index];
            return v.state != state_e::FREE && v.generation == voice.id >> INDEX_BITS ? &v : nullptr;
        }

        // null: ended, or never one
        playing_t* find(voice_t voice)
        {
            playing_t* v = find_any(voice);
            return v && v->state != state_e::STOPPING ? v : nullptr;
        }

        // the next voice of the sound needs none of its own
        void give_back(std::unique_ptr<decoder_t>& decoder, const std::shared_ptr<sound_data_t>& data)
        {
            if (decoder && data && !data->decoder)
            {
                decoder->seek(0);
                data->decoder = std::move(decoder);
            }
            decoder.reset();
        }

        void free_voice(playing_t& v)
        {
            give_back(v.decoder, v.data);
            const u32 generation = v.generation;
            v = {};
            v.generation = generation;
            g_playing.give(index_of(v));
        }

        // the mixer is done with it
        void free_slot(u32 index)
        {
            slot_t& slot = g_slots[index];
            playing_t* v = find_any(slot.voice);
            if (v && v->lent == index)
            {
                v->decoder = std::move(slot.decoder);
                v->lent = NONE;
            }
            else
            {
                give_back(slot.decoder, slot.data);
                // its end, or the end of its fade
                if (v && v->slot == index) { free_voice(*v); }
            }
            slot.voice = {};
            slot.data.reset();
            g_wish.voices[index].generation = 0;
            g_mixed.give(index);
        }

        // the sound is loaded
        void begin(playing_t& v, const sound_t& sound)
        {
            v.data = sound.data;
            v.sound_gain = sound.gain;
            v.channels = sound.channels;
            v.frames = sound.frames;
            const u64 at =
                static_cast<u64>(std::min(not_negative(v.desc.start), MAX_START) * static_cast<f64>(SAMPLE_RATE));
            v.frame = static_cast<f64>(v.desc.loop ? at % sound.frames : std::min(at, sound.frames));
            v.clock = g_mixer.blocks();
            v.seek = v.compressed() && v.frame > 0.0;
            v.fade.start = v.clock;
            v.state = state_e::PLAYING;
        }

        void end(playing_t& v, f32 fade_out)
        {
            if (v.state == state_e::STOPPING) { return; }
            if (v.slot == NONE)
            {
                free_voice(v);
                return;
            }
            v.fade = level(v.fade.at(g_mixer.blocks()), 0.0f, fade_out);
            voice_state_t& to = g_wish.voices[v.slot];
            to.fade = ramp(v.fade);
            to.stop = true;
            v.state = state_e::STOPPING;
        }

        // ---- the buses

        // NONE: the mixer has none of this name
        u32 find_bus(std::string_view name)
        {
            const u32 bus = g_layout.find(name);
            if (bus == NONE && std::ranges::find(g_unknown, name) == g_unknown.end())
            {
                g_unknown.emplace_back(name);
                std::string names;
                for (const bus_layout_t::entry_t& b : g_layout.buses) { names += (names.empty() ? "" : ", ") + b.name; }
                TAU_LOG_WARN("AUDIO", "No bus '{}' in the mixer: {}", name, names);
            }
            return bus;
        }

        // a sound's
        u32 bus_of(std::string_view name)
        {
            const u32 bus = name.empty() ? g_layout.default_bus : find_bus(name);
            return bus != NONE ? bus : g_layout.default_bus;
        }

        // what plays and what the game changed stay on their buses, by name
        void use_layout(bus_layout_t layout)
        {
            if (layout == g_layout) { return; }
            std::array<u32, MAX_BUSES> now = {};
            std::array<bus_t, MAX_BUSES> buses = {};
            for (u32 b = 0; b < g_layout.buses.size(); b++)
            {
                const u32 to = layout.find(g_layout.buses[b].name);
                now[b] = to != NONE ? to : layout.default_bus;
                if (to != NONE) { buses[to] = g_buses[b]; }
            }
            for (u32 i = 0; i < g_playing.used; i++)
            {
                playing_t& v = g_voices[g_playing.order[i]];
                v.bus = now[v.bus];
            }
            // fading ones too, nobody's any more
            for (u32 i = 0; i < g_mixed.used; i++)
            {
                voice_state_t& to = g_wish.voices[g_mixed.order[i]];
                to.bus = static_cast<u8>(now[to.bus]);
            }
            g_layout = std::move(layout);
            g_buses = buses;
            for (u32 b = 0; b < MAX_BUSES; b++)
            {
                g_wish.buses[b] = {
                    .volume = {.target = volume_of(g_buses[b].volume), .seq = ++g_ramps}
                };
            }
            g_unknown.clear();
        }

        // the project's mixer, when it is another one or was edited
        void read_mixer()
        {
            const data_asset_t* asset = assets::get(g_mixer_asset);
            const u32 version = asset ? asset->version : 0;
            if (version == g_mixer_version) { return; }
            g_mixer_version = version;

            const audio_mixer_t* mixer = data::get<audio_mixer_t>(g_mixer_asset);
            std::vector<std::string> problems;
            use_layout(make_layout(mixer ? *mixer : audio_mixer_t{}, problems));
            for (const std::string& problem : problems)
            {
                TAU_LOG_WARN("AUDIO", "{}: {}", assets::path_of(g_mixer_asset.handle), problem);
            }
        }

        // every bus' volume and pitch this frame, whether it stands still
        void settle_buses(bool held)
        {
            const audio_settings_t& player = options::get<audio_settings_t>();
            for (u32 b = 0; b < g_layout.buses.size(); b++)
            {
                const bus_layout_t::entry_t& mixer = g_layout.buses[b];
                const f32 slider = std::min(not_negative(player.volume(mixer.name)), 1.0f);
                bus_state_t& to = g_wish.buses[b];
                to.into = static_cast<u8>(mixer.into);
                to.gain = slider * slider * volume_of(mixer.volume);

                bus_t& bus = g_buses[b];
                bus.loud = to.gain * volume_of(bus.volume);
                bus.all_pitch = mixer.pitch * bus.pitch;
                bus.held = bus.paused || (held && mixer.follows_game_time);
                if (b == 0) { continue; }
                const bus_t& into = g_buses[mixer.into];
                bus.loud *= into.loud;
                bus.all_pitch *= into.all_pitch;
                bus.held |= into.held;
            }
            const bool away = g_stream && !player.in_background && !SDL_GetKeyboardFocus();
            if (g_muted || away) { g_wish.buses[0].gain = 0.0f; }
        }

        // ---- the mixer's slots

        void take_slot(playing_t& v)
        {
            // the mixer fades its decoder out
            if (v.lent != NONE) { return; }
            const u32 index = g_mixed.take();
            if (index == NONE) { return; }

            slot_t& slot = g_slots[index];
            slot.generation = slot.generation == MAX_GENERATION ? 1 : slot.generation + 1;
            slot.voice = handle_of(v);
            slot.data = v.data;
            v.slot = index;

            const u64 start = static_cast<u64>(v.frame);
            voice_state_t& to = g_wish.voices[index];
            to = {};
            to.generation = slot.generation;
            to.channels = v.channels;
            to.frames = v.frames;
            to.start = start;
            to.volume = ramp(v.volume);
            to.fade = ramp(v.fade);
            to.soft_start = v.resumes;
            if (!v.compressed()) { to.pcm = v.data->samples.data(); }
            else
            {
                slot.decoder = v.decoder ? std::move(v.decoder) : std::move(v.data->decoder);
                // a second one of the same sound at once
                if (!slot.decoder) { slot.decoder = decoder_t::open(v.data->format, v.data->file, v.data->mixed_down); }
                if (v.seek) { slot.decoder->seek(start); }
                v.seek = false;
                to.decoder = slot.decoder.get();
            }
            v.resumes = true;
            g_mixer.rewind(index, start);
        }

        // source frames into the sound; past the end: rounds before this one, also of a loop just turned off
        f64 frame_of(const playing_t& v)
        {
            if (v.slot == NONE) { return v.frame; }
            const u64 played = g_mixer.played(v.slot);
            return static_cast<f64>(played > v.frames ? played % v.frames : played);
        }

        // out of the mixer, its clock goes on; reach: how much of it was heard
        void rest(playing_t& v, f32 reach)
        {
            v.frame = frame_of(v);
            v.clock = g_mixer.blocks();
            slot_t& slot = g_slots[v.slot];
            voice_state_t& to = g_wish.voices[v.slot];
            to.fade = ramp(level(v.fade.at(v.clock), 0.0f, reach > HEARD ? QUICK_FADE : 0.0f));
            to.stop = true;
            if (v.compressed()) { v.lent = v.slot; }
            else
            {
                slot.voice = {};
            }
            v.slot = NONE;
        }

        // coming back into an mp3 / ogg means decoding up to there: its loops hold their place, the rest is mixed on
        bool can_rest(const playing_t& v) { return !v.compressed() || v.desc.loop; }
        bool gives_way(const playing_t& v) { return can_rest(v) && g_layout.buses[v.bus].gives_way; }
        f32 pitch_of(const playing_t& v) { return v.desc.pitch * g_buses[v.bus].all_pitch; }
        bool paused(const playing_t& v) { return v.paused || g_buses[v.bus].held; }

        // a resting voice's clock; it may end
        void pass_time(playing_t& v)
        {
            const u64 now = g_mixer.blocks();
            const u64 blocks = now - std::exchange(v.clock, now);
            if (v.compressed() || paused(v)) { return; }
            const f32 wish = pitch_of(v);
            const f64 pitch = wish > MIN_PITCH ? static_cast<f64>(std::min(wish, MAX_PITCH)) : MIN_PITCH;
            const f64 frames = static_cast<f64>(v.frames);
            v.frame += static_cast<f64>(blocks * BLOCK) * pitch;
            if (v.frame < frames) { return; }
            if (v.desc.loop) { v.frame = std::fmod(v.frame, frames); }
            else
            {
                free_voice(v);
            }
        }

        // ---- what reaches the listener

        void set_gain(playing_t& v, f32 ll, f32 lr, f32 rl, f32 rr)
        {
            v.gain[0][0] = ll * v.sound_gain;
            v.gain[0][1] = lr * v.sound_gain;
            v.gain[1][0] = rl * v.sound_gain;
            v.gain[1][1] = rr * v.sound_gain;
        }

        void hear_everywhere(playing_t& v)
        {
            // the middle as recorded, a side alone at the ends
            const f32 pan = std::clamp(v.desc.pan, -1.0f, 1.0f);
            const f32 left = std::min(1.0f, 1.0f - pan);
            const f32 right = std::min(1.0f, 1.0f + pan);
            v.reach = 1.0f;
            if (v.channels == 2) { set_gain(v, left, 0.0f, 0.0f, right); }
            else
            {
                set_gain(v, left, 0.0f, right, 0.0f);
            }
        }

        // to the left ear from the sound's left and right, to the right ear, and how much arrives
        using heard_t = std::array<f32, 5>;

        // the same power from every direction; ahead each ear gets half of it
        heard_t hear_one(const arrival_t& arrival, f32 radius, u32 channels, const vec3& to_right)
        {
            // 0 around the listener, 1 a point beside it
            const f32 point = std::min(arrival.distance / radius, 1.0f);
            const f32 to = length(arrival.towards);
            const f32 across = to > 0.0f ? dot(arrival.towards, to_right) / to * point : 0.0f;
            const f32 angle = (1.0f + SIDE * across) * QUARTER_PI;
            const f32 left = std::cos(angle) * arrival.reach;
            const f32 right = std::sin(angle) * arrival.reach;
            if (channels == 1) { return {left, 0.0f, right, 0.0f, arrival.reach}; }
            // a stereo sound opens up inside its radius
            const f32 both = 0.5f * point;
            const f32 own = (1.0f - point) * HALF_POWER * arrival.reach;
            return {left * both + own, left * both, right * both, right * both + own, arrival.reach};
        }

        // over every way it takes to the listener, their powers together
        void hear_from(playing_t& v, const detail::listener_t& listener)
        {
            arrival_t arrivals[ways_t::MAX_WAYS + 1];
            const ways_t::source_t source = {
                .point = v.point,
                .radius = std::clamp(not_negative(v.desc.radius), MIN_RADIUS, MAX_RADIUS),
                .range = v.desc.range,
                .farthest = v.desc.range * (v.slot != NONE ? STAY_RANGE : 1.0f),
            };
            const u32 count = listener.valid ? g_ways.find(source, arrivals) : 0;
            if (count == 0)
            {
                v.reach = 0.0f;
                set_gain(v, 0.0f, 0.0f, 0.0f, 0.0f);
                return;
            }

            heard_t heard = hear_one(arrivals[0], source.radius, v.channels, listener.right);
            if (count > 1)
            {
                for (f32& x : heard) { x *= x; }
                for (u32 i = 1; i < count; i++)
                {
                    const heard_t more = hear_one(arrivals[i], source.radius, v.channels, listener.right);
                    for (u32 k = 0; k < heard.size(); k++) { heard[k] += more[k] * more[k]; }
                }
                for (f32& x : heard) { x = std::sqrt(x); }
            }
            // past the range it still counts as heard, at 0: it stays
            v.reach = std::max(heard[4], 1e-6f);
            set_gain(v, heard[0], heard[1], heard[2], heard[3]);
        }

        // false: its entity is gone
        bool follow(playing_t& v, world_t& world)
        {
            place_t& at = v.desc.at;
            if (!at.entity.world) { v.point = at.point; }
            else if (at.entity.world == &world && at.entity.has<transform_t>())
            {
                v.point = at.entity.shown_world_position();
            }
            else
            {
                at = v.point;
                return false;
            }
            return true;
        }

        // no sound with a place is heard from farther than this
        f32 farthest()
        {
            f32 out = 0.0f;
            for (u32 i = 0; i < g_playing.used; i++)
            {
                const playing_t& v = g_voices[g_playing.order[i]];
                if (v.desc.at.set && v.desc.range > out) { out = v.desc.range; }
            }
            return out * STAY_RANGE;
        }

        // every voice's place, time and gain; the loudest get the mixer's slots
        void hear(world_t& world, const detail::listener_t& listener)
        {
            const f32 range = farthest();
            if (listener.valid && range > 0.0f)
            {
                g_ways.build(detail::find_openings(world), listener.position, range);
            }

            u32 wanting = 0;
            for (u32 i = g_playing.used; i-- > 0;)
            {
                playing_t& v = g_voices[g_playing.order[i]];
                if (v.state == state_e::LOADING) { continue; }
                const f32 before = v.reach;
                if (!v.desc.at.set) { hear_everywhere(v); }
                else
                {
                    if (!follow(v, world) && v.desc.loop && v.state == state_e::PLAYING)
                    {
                        const bool gone = v.slot == NONE;
                        end(v, QUICK_FADE);
                        if (gone) { continue; }
                    }
                    hear_from(v, listener);
                }
                if (v.state == state_e::STOPPING) { continue; }

                if (v.reach == 0.0f && can_rest(v))
                {
                    if (v.slot != NONE) { rest(v, before); }
                    else
                    {
                        pass_time(v);
                    }
                    continue;
                }
                f32 loud = std::numeric_limits<f32>::max();
                if (gives_way(v))
                {
                    loud = v.volume.target * g_buses[v.bus].loud * v.sound_gain * v.reach *
                           (v.slot != NONE ? STAY_LOUDER : 1.0f);
                }
                g_wanting[wanting++] = {loud, g_playing.order[i]};
            }

            u32 mixed = wanting;
            if (wanting > MAX_MIXED)
            {
                mixed = MAX_MIXED;
                // the index: the same ones on every run
                std::nth_element(g_wanting.begin(), g_wanting.begin() + mixed, g_wanting.begin() + wanting,
                                 std::greater<>());
            }
            for (u32 i = mixed; i < wanting; i++)
            {
                playing_t& v = g_voices[g_wanting[i].second];
                // none of those that never give way
                if (!gives_way(v)) { continue; }
                if (v.slot != NONE) { rest(v, v.reach); }
                else
                {
                    pass_time(v);
                }
            }
            for (u32 i = 0; i < wanting; i++)
            {
                playing_t& v = g_voices[g_wanting[i].second];
                if (i >= mixed && (v.state == state_e::FREE || gives_way(v))) { continue; }
                if (v.slot == NONE) { take_slot(v); }
            }
        }

        // a sound that waits for its load stays
        void asset_roots(std::vector<asset_handle_t>& out)
        {
            for (u32 i = 0; i < g_playing.used; i++)
            {
                const playing_t& v = g_voices[g_playing.order[i]];
                if (v.state == state_e::LOADING) { out.push_back(v.sound); }
            }
        }

        void write_wish()
        {
            for (u32 i = 0; i < g_playing.used; i++)
            {
                const playing_t& v = g_voices[g_playing.order[i]];
                if (v.slot == NONE) { continue; }
                voice_state_t& to = g_wish.voices[v.slot];
                to.bus = static_cast<u8>(v.bus);
                to.loop = v.desc.loop;
                // a paused one that is stopped never sounds again
                to.paused = paused(v) || (v.state == state_e::STOPPING && to.paused);
                to.pitch = pitch_of(v);
                std::memcpy(to.gain, v.gain, sizeof(to.gain));
            }
            g_wish.count = 0;
            for (u32 i = 0; i < g_mixed.used; i++) { g_wish.count = std::max(g_wish.count, g_mixed.order[i] + 1u); }
        }

        void update_stats(f64 real_dt)
        {
            g_stats_time += real_dt;
            if (g_stats_time < STATS_SECONDS) { return; }
            g_stats_time = 0.0;
            const mixer_t::load_t load = g_mixer.take_load();
            const f64 seconds = static_cast<f64>(load.blocks) * BLOCK / SAMPLE_RATE;
            g_stats.voices = g_playing.used;
            g_stats.mixed = g_mixed.used;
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

    f32 audio_settings_t::volume(std::string_view bus) const
    {
        const auto at = std::ranges::find(volumes, bus, &player_volume_t::bus);
        return at != volumes.end() ? at->volume : 1.0f;
    }

    void audio_settings_t::set_volume(std::string_view bus, f32 volume)
    {
        volume = std::min(not_negative(volume), 1.0f);
        const auto at = std::ranges::find(volumes, bus, &player_volume_t::bus);
        if (at != volumes.end()) { at->volume = volume; }
        else
        {
            volumes.push_back({std::string(bus), volume});
        }
    }

    voice_t play(asset_t<sound_t> sound, const play_desc_t& desc)
    {
        const asset_state_e state = assets::state(sound);
        if (state == asset_state_e::NONE || state == asset_state_e::FAILED) { return {}; }
        const entity_ref_t at = desc.at.entity;
        if (desc.at.set && at.world && !at.has<transform_t>()) { return {}; }

        const u32 index = g_playing.take();
        if (index == NONE)
        {
            if (!g_full_warned)
            {
                g_full_warned = true;
                TAU_LOG_WARN("AUDIO", "{} sounds at once: no more are played", MAX_VOICES);
            }
            return {};
        }

        playing_t& v = g_voices[index];
        v.generation = v.generation == MAX_GENERATION ? 1 : v.generation + 1;
        v.sound = sound;
        v.desc = desc;
        v.desc.bus = {};
        v.bus = bus_of(desc.bus);
        v.point = at.world ? at.world_position() : desc.at.point;
        v.volume = level(desc.volume, desc.volume, 0.0f);
        v.fade = level(desc.fade_in > 0.0f ? 0.0f : 1.0f, 1.0f, desc.fade_in);
        v.state = state_e::LOADING;
        if (const sound_t* loaded = assets::get(sound)) { begin(v, *loaded); }
        return handle_of(v);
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
        if (playing_t* v = find(voice)) { end(*v, fade_out); }
    }

    void stop(std::string_view bus, f32 fade_out)
    {
        const u32 stopped = find_bus(bus);
        if (stopped == NONE) { return; }
        for (u32 i = g_playing.used; i-- > 0;)
        {
            playing_t& v = g_voices[g_playing.order[i]];
            if (g_layout.goes_into(v.bus, stopped)) { end(v, fade_out); }
        }
    }

    bool is_playing(voice_t voice) { return find(voice) != nullptr; }

    f32 position(voice_t voice)
    {
        const playing_t* v = find(voice);
        if (!v) { return 0.0f; }
        return v->state == state_e::LOADING ? v->desc.start : static_cast<f32>(frame_of(*v) / SAMPLE_RATE);
    }

    void set_volume(voice_t voice, f32 volume, f32 seconds)
    {
        playing_t* v = find(voice);
        if (!v || (v->desc.volume == volume && seconds == 0.0f)) { return; }
        v->desc.volume = volume;
        const bool moves = v->state == state_e::PLAYING && seconds > 0.0f;
        v->volume = level(moves ? v->volume.at(g_mixer.blocks()) : volume, volume, moves ? seconds : 0.0f);
        if (v->slot != NONE) { g_wish.voices[v->slot].volume = ramp(v->volume); }
    }

    void set_pitch(voice_t voice, f32 pitch)
    {
        if (playing_t* v = find(voice)) { v->desc.pitch = pitch; }
    }

    void set_pan(voice_t voice, f32 pan)
    {
        if (playing_t* v = find(voice)) { v->desc.pan = pan; }
    }

    void set_loop(voice_t voice, bool loop)
    {
        if (playing_t* v = find(voice)) { v->desc.loop = loop; }
    }

    void set_paused(voice_t voice, bool paused)
    {
        if (playing_t* v = find(voice)) { v->paused = paused; }
    }

    void set_place(voice_t voice, const place_t& at)
    {
        if (playing_t* v = find(voice)) { v->desc.at = at; }
    }

    void set_range(voice_t voice, f32 radius, f32 range)
    {
        playing_t* v = find(voice);
        if (!v) { return; }
        v->desc.radius = radius;
        v->desc.range = range;
    }

    void set_volume(std::string_view bus, f32 volume, f32 seconds)
    {
        const u32 b = find_bus(bus);
        if (b == NONE || (g_buses[b].volume == volume && seconds == 0.0f)) { return; }
        g_buses[b].volume = volume;
        g_wish.buses[b].volume = {.target = volume_of(volume), .seconds = not_negative(seconds), .seq = ++g_ramps};
    }

    void set_pitch(std::string_view bus, f32 pitch)
    {
        if (const u32 b = find_bus(bus); b != NONE) { g_buses[b].pitch = pitch; }
    }

    void set_paused(std::string_view bus, bool paused)
    {
        if (const u32 b = find_bus(bus); b != NONE) { g_buses[b].paused = paused; }
    }

    f32 volume(std::string_view bus)
    {
        const u32 b = find_bus(bus);
        return b != NONE ? g_buses[b].volume : 1.0f;
    }

    bool is_paused(std::string_view bus)
    {
        const u32 b = find_bus(bus);
        return b != NONE && g_buses[b].paused;
    }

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
            for (u32 i = g_playing.used; i-- > 0;) { free_voice(g_voices[g_playing.order[i]]); }
            for (u32 i = g_mixed.used; i-- > 0;) { free_slot(g_mixed.order[i]); }
            g_capture = {};
            use_mixer({});
        }

        void use_mixer(std::string_view path)
        {
            asset_t<data_asset_t> next;
            if (!path.empty()) { next = assets::pin(assets::load<data_asset_t>(std::string(path))); }
            const asset_t<data_asset_t> previous = std::exchange(g_mixer_asset, next);
            if (previous) { assets::unpin(previous.handle); }

            // another one's may be the same
            g_mixer_version = ~0u;
            read_mixer();
            if (path.empty()) { return; }
            if (data::get<audio_mixer_t>(next))
            {
                TAU_LOG_INFO("AUDIO", "Mixer {}: {} buses", path, g_layout.buses.size() - 1);
            }
            else
            {
                TAU_LOG_ERROR("AUDIO", "No audio mixer at {}, there is only the master bus", path);
            }
        }

        asset_handle_t mixer() { return g_mixer_asset.handle; }
        const char* bus_name(u32 index)
        { return index < g_layout.buses.size() ? g_layout.buses[index].name.c_str() : ""; }

        bool has_bus(std::string_view name) { return g_layout.find(name) != NONE; }
        std::string_view ui_bus() { return g_layout.buses[g_layout.ui_bus].name; }

        void begin_play()
        {
            end_play();
            g_full_warned = false;
            g_unknown.clear();
        }

        void end_play()
        {
            stop(MASTER, QUICK_FADE);
            for (u32 b = 0; b < MAX_BUSES; b++)
            {
                g_buses[b] = {};
                g_wish.buses[b].volume = {.seq = ++g_ramps};
            }
        }

        void change(voice_t voice, const play_desc_t& desc)
        {
            playing_t* v = find(voice);
            if (!v) { return; }
            if (v->desc.volume != desc.volume) { set_volume(voice, desc.volume); }
            const f32 fade_in = v->desc.fade_in;
            const f32 start = v->desc.start;
            v->desc = desc;
            v->desc.bus = {};
            v->bus = bus_of(desc.bus);
            v->desc.fade_in = fade_in;
            v->desc.start = start;
        }

        bool is_mixed(voice_t voice)
        {
            const playing_t* v = find(voice);
            return v && v->slot != NONE;
        }

        voice_t audition(world_t& world, ecs::entity_t entity, const mat4& from)
        {
            const audio_source_t* source = world.registry.try_get<audio_source_t>(entity);
            if (!source || world.simulating()) { return {}; }
            audition_t& a = g_audition;
            const play_desc_t desc = source_desc(*source, {&world, entity});
            if (a.entity != entity || a.sound != source->sound || !a.voice)
            {
                stop(a.voice, QUICK_FADE);
                a.voice = play(source->sound, desc);
            }
            else
            {
                change(a.voice, desc);
            }
            a.entity = entity;
            a.sound = source->sound;
            a.listener = {translation_of(from), normalize(from[0].xyz()), true};
            a.wanted = is_playing(a.voice);
            if (!a.wanted) { a.voice = {}; }
            return a.voice;
        }

        void set_muted(bool muted) { g_muted = muted; }

        void update(world_t& world, f64 real_dt)
        {
            for (u32 i = g_mixed.used; i-- > 0;)
            {
                const u32 index = g_mixed.order[i];
                if (g_mixer.ended(index, g_slots[index].generation)) { free_slot(index); }
            }

            update_sources(world);
            const bool auditions = std::exchange(g_audition.wanted, false);
            if (!auditions) { stop(std::exchange(g_audition.voice, {}), QUICK_FADE); }

            for (u32 i = g_playing.used; i-- > 0;)
            {
                playing_t& v = g_voices[g_playing.order[i]];
                if (v.state != state_e::LOADING) { continue; }
                const asset_state_e state = assets::state(v.sound);
                if (const sound_t* loaded = assets::get(v.sound)) { begin(v, *loaded); }
                else if (state == asset_state_e::NONE || state == asset_state_e::FAILED) { free_voice(v); }
            }

            const bool held = world.simulating() && world.time_scale() == 0.0f;
            read_mixer();
            settle_buses(held);
            hear(world, auditions ? g_audition.listener : find_listener(world));
            write_wish();
            g_mixer.publish(g_wish);

            if (!g_stream)
            {
                g_owed += std::min(real_dt, MAX_MIXED_TIME) * SAMPLE_RATE;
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
        using bus_t = audio::bus_desc_t;
        structure<bus_t>(types, label("Bus"))
            .field<&bus_t::name>()
            .field<&bus_t::parent>(label("Goes Into"),
                                   tooltip("The bus whose volume, pitch and pause count for this one too"))
            .field<&bus_t::volume>(range(0.0, 2.0), tooltip("1 as it comes in, 0.5 is 6 dB less"))
            .field<&bus_t::pitch>(range(1.0 / 64.0, 4.0), tooltip("2 an octave up and twice as fast"))
            .field<&bus_t::follows_game_time>(
                label("Stops With the Game"),
                tooltip("Its sounds hold while the time scale is 0, as in a pause menu; so do those of a bus that goes "
                        "into this one"))
            .field<&bus_t::gives_way>(
                tooltip("With more than 128 sounds at once the quietest of these are left out until there is room"));
        data_type<audio::audio_mixer_t>(types, label("Audio Mixer"))
            .field<&audio::audio_mixer_t::volume>(label("Master"), range(0.0, 2.0), tooltip("Over every bus"))
            .field<&audio::audio_mixer_t::buses>()
            .field<&audio::audio_mixer_t::default_bus>(tooltip("Of sounds that name no bus, or one that is not here"))
            .field<&audio::audio_mixer_t::ui_bus>(label("UI Sounds"), tooltip("Of the sounds of a UI's controls"));

        using settings_t = audio::audio_settings_t;
        structure<audio::player_volume_t>(types)
            .field<&audio::player_volume_t::bus>()
            .field<&audio::player_volume_t::volume>(range(0.0, 1.0));
        options_type<settings_t>(types, label("Audio"))
            .field<&settings_t::volumes>()
            .field<&settings_t::in_background>(tooltip("Sounds go on while another window has the focus"));
    }
} // namespace tau::reflection
