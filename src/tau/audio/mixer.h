#pragma once

#include "tau/audio/resampler.h"
#include "tau/defines.h"

#include <array>
#include <atomic>

namespace tau::audio
{
    struct decoder_t;

    // frames per block: what a gain takes to change
    constexpr u32 BLOCK = 256;
    constexpr u32 SLOTS = 160;
    constexpr u32 MAX_BUSES = 32;
    constexpr f32 MIN_PITCH = 1.0f / 64.0f;
    constexpr f32 MAX_PITCH = 4.0f;

    // from where the value is to target over seconds, each time seq changes; a new sound's value starts at from
    struct ramp_t
    {
        f32 from = 1.0f;
        f32 target = 1.0f;
        f32 seconds = 0.0f;
        u32 seq = 0;
    };

    // what the game wants of a slot
    struct voice_state_t
    {
        // 0: nothing; another one: a new sound
        u32 generation = 0;
        u8 bus = 0;
        bool loop = false;
        bool paused = false;
        // ends once its fade is at 0
        bool stop = false;

        // one of them: 16 bit interleaved samples, or a decoder already at start
        const i16* pcm = nullptr;
        decoder_t* decoder = nullptr;
        u32 channels = 0;
        u64 frames = 0;
        u64 start = 0;

        f32 pitch = 1.0f;
        // [to left / right][from left / right], reached as the next state comes
        f32 gain[MAX_CHANNELS][MAX_CHANNELS] = {};
        ramp_t volume;
        // equal power
        ramp_t fade;
        // a new sound comes in over a block, not at its gain: it starts in its middle
        bool soft_start = false;
    };

    struct bus_state_t
    {
        // the bus it goes into, before it in the list
        u8 into = 0;
        f32 gain = 1.0f;
        ramp_t volume;
    };

    struct mix_state_t
    {
        std::array<voice_state_t, SLOTS> voices;
        // slots in use end here
        u32 count = 0;
        // bus 0 is the master
        std::array<bus_state_t, MAX_BUSES> buses;
    };

    // sounds to blocks of stereo. One thread publishes whole states, one mixes from the newest; neither waits, and
    // mixing allocates nothing
    struct mixer_t
    {
        mixer_t();

        void publish(const mix_state_t& state);
        // the mixing thread is done with what this slot's generation played: free to delete
        bool ended(u32 slot, u32 generation) const
        { return m_shared[slot].ended.load(std::memory_order_acquire) == generation; }
        // the publishing thread, before it publishes a new generation there
        void rewind(u32 slot, u64 frame) { m_shared[slot].played.store(frame, std::memory_order_relaxed); }
        // source frames played, loops counted on
        u64 played(u32 slot) const { return m_shared[slot].played.load(std::memory_order_relaxed); }
        // mixed since the start, the mixer's clock
        u64 blocks() const { return m_blocks.load(std::memory_order_relaxed); }

        struct load_t
        {
            u64 blocks = 0;
            u64 ns = 0;
            u64 worst_ns = 0;
            // sounding ones in the last block
            u32 voices = 0;
            // the loudest sample since the last call, 1 the limit
            f32 peak = 0.0f;
        };
        // since the last call; the publishing thread
        load_t take_load();

        // the mixing thread: BLOCK interleaved stereo frames
        void mix(f32* out);

      private:
        struct ramp_value_t
        {
            f32 value = 1.0f;
            f32 from = 1.0f;
            f32 target = 1.0f;
            u32 left = 0;
            u32 total = 0;
            u32 seq = 0;

            void start(const ramp_t& wish);
            void follow(const ramp_t& wish);
            void advance();
        };

        struct voice_t
        {
            u32 generation = 0;
            bool ended = true;
            // starts at its gain, not from silence
            bool fresh = true;
            // the window is behind the position: it was skipped while silent
            bool stale = false;
            // the next source frame to read
            u64 at = 0;
            // past window[1], in 2^-32 frames
            u32 fraction = 0;
            // frames of silence read past the end
            u32 past_end = 0;
            u64 played = 0;
            // the wish's, on its way
            f32 side[MAX_CHANNELS][MAX_CHANNELS] = {};
            // side with the volumes, at the last block's end
            f32 gain[MAX_CHANNELS][MAX_CHANNELS] = {};
            // the frames around the position: one before, two after
            f32 window[MAX_CHANNELS][4] = {};
            ramp_value_t volume;
            ramp_value_t fade;
        };

        struct shared_t
        {
            std::atomic<u32> ended = 0;
            std::atomic<u64> played = 0;
        };

        void mix_voice(voice_t& voice, const voice_state_t& wish, shared_t& shared);
        u32 read_pcm(voice_t& voice, const voice_state_t& wish, f32* const* to, u32 count);
        void skip_pcm(voice_t& voice, const voice_state_t& wish, u32 count);
        void limit();

        // a triple buffer: the publisher's, the newest, the mixer's
        static constexpr u32 FRESH = 4;
        std::array<mix_state_t, 3> m_states;
        u32 m_writing = 0;
        std::atomic<u32> m_newest = 1;
        u32 m_reading = 2;

        std::array<shared_t, SLOTS> m_shared;
        std::atomic<u64> m_blocks = 0;
        std::atomic<u64> m_ns = 0;
        std::atomic<u64> m_worst_ns = 0;
        std::atomic<u32> m_sounding = 0;
        std::atomic<f32> m_peak = 0.0f;
        load_t m_taken;

        // the mixing thread's
        std::array<voice_t, SLOTS> m_voices;
        std::array<ramp_value_t, MAX_BUSES> m_bus_volumes;
        std::array<f32, MAX_BUSES> m_bus_levels;
        u32 m_block_voices = 0;
        // blocks since the newest state, from one to the next on average, and left until the next one is due
        u32 m_state_age = 0;
        f32 m_state_gap = 1.0f;
        u32 m_state_due = 1;
        f32 m_limit = 1.0f;
        alignas(32) f32 m_mix[MAX_CHANNELS][BLOCK];
        alignas(32) f32 m_pitched[MAX_CHANNELS][BLOCK];
        // the window, then what a block reads at MAX_PITCH
        alignas(32) f32 m_source[MAX_CHANNELS][4 + BLOCK * static_cast<u32>(MAX_PITCH) + 4];
    };
} // namespace tau::audio
