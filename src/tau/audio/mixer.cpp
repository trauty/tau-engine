#include "tau/audio/mixer.h"

#include "tau/audio/decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
    #include <xmmintrin.h>
    #define TAU_AUDIO_SSE 1
#endif

namespace tau::audio
{
    namespace
    {
        constexpr f32 HALF_PI = 1.57079632679f;
        constexpr f32 FROM_PCM16 = 1.0f / 32768.0f;
        constexpr f64 FRACTION = 4294967296.0;
        constexpr f32 CEILING = 0.98f;
        constexpr f32 RELEASE_SECONDS = 0.1f;
        // a gain takes at most this many blocks to a new state's (43 ms: 23 frames a second)
        constexpr u32 MAX_GLIDE = 8;

        // how far a block's frames are on the way to its end
        struct block_ramp_t
        {
            alignas(32) f32 at[BLOCK];
            constexpr block_ramp_t() : at()
            {
                for (u32 i = 0; i < BLOCK; i++) { at[i] = static_cast<f32>(i + 1) / static_cast<f32>(BLOCK); }
            }
        };
        constexpr block_ramp_t RAMP;

        u64 now_ns()
        {
            return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
        }

        // a decoder fading out would run into denormals, slow by 100x
        struct flush_denormals_t
        {
#ifdef TAU_AUDIO_SSE
            // flush to zero, denormals are zero
            static constexpr u32 BITS = 0x8040;
            u32 before = _mm_getcsr();
            flush_denormals_t() { _mm_setcsr(before | BITS); }
            ~flush_denormals_t() { _mm_setcsr(before); }
#else
            flush_denormals_t() {}
#endif
            flush_denormals_t(const flush_denormals_t&) = delete;
            flush_denormals_t& operator=(const flush_denormals_t&) = delete;
        };

        void add(f32* __restrict out, const f32* __restrict in, f32 from, f32 to)
        {
            if (from == to)
            {
                for (u32 i = 0; i < BLOCK; i++) { out[i] += in[i] * to; }
                return;
            }
            const f32 way = to - from;
            for (u32 i = 0; i < BLOCK; i++) { out[i] += in[i] * (from + way * RAMP.at[i]); }
        }

        // Catmull-Rom through the four frames around each position
        void pitch_cubic(const f32* __restrict in, u32 fraction, u64 step, f32* __restrict out)
        {
            u64 position = fraction;
            for (u32 i = 0; i < BLOCK; i++, position += step)
            {
                const f32* s = in + (position >> 32);
                const f32 t = static_cast<f32>(static_cast<u32>(position) >> 8) * (1.0f / 16777216.0f);
                const f32 a = 0.5f * (s[2] - s[0]);
                const f32 b = s[0] - 2.5f * s[1] + 2.0f * s[2] - 0.5f * s[3];
                const f32 c = 0.5f * (s[3] - s[0]) + 1.5f * (s[1] - s[2]);
                out[i] = ((c * t + b) * t + a) * t + s[1];
            }
        }

        void from_pcm(const i16* __restrict in, u32 channels, u32 count, f32* const* to, u32 offset)
        {
            if (channels == 1)
            {
                f32* __restrict out = to[0] + offset;
                for (u32 i = 0; i < count; i++) { out[i] = static_cast<f32>(in[i]) * FROM_PCM16; }
                return;
            }
            f32* __restrict left = to[0] + offset;
            f32* __restrict right = to[1] + offset;
            for (u32 i = 0; i < count; i++)
            {
                left[i] = static_cast<f32>(in[i * 2]) * FROM_PCM16;
                right[i] = static_cast<f32>(in[i * 2 + 1]) * FROM_PCM16;
            }
        }
    } // namespace

    void mixer_t::ramp_value_t::start(const ramp_t& wish)
    {
        *this = {};
        value = wish.from;
        target = wish.from;
        // its own ramp starts here
        seq = wish.seq - 1;
    }

    void mixer_t::ramp_value_t::follow(const ramp_t& wish)
    {
        if (wish.seq == seq) { return; }
        seq = wish.seq;
        from = value;
        target = wish.target;
        total = static_cast<u32>(std::clamp(wish.seconds, 0.0f, 3600.0f) * SAMPLE_RATE);
        left = total;
    }

    void mixer_t::ramp_value_t::advance()
    {
        left -= std::min(left, BLOCK);
        value = left == 0 ? target : target + (from - target) * (static_cast<f32>(left) / static_cast<f32>(total));
    }

    mixer_t::mixer_t() { m_bus_levels.fill(1.0f); }

    void mixer_t::publish(const mix_state_t& state)
    {
        mix_state_t& to = m_states[m_writing];
        std::copy_n(state.voices.begin(), state.count, to.voices.begin());
        to.count = state.count;
        to.buses = state.buses;
        m_writing = m_newest.exchange(m_writing | FRESH, std::memory_order_acq_rel) & ~FRESH;
    }

    mixer_t::load_t mixer_t::take_load()
    {
        load_t now;
        now.blocks = m_blocks.load(std::memory_order_relaxed);
        now.ns = m_ns.load(std::memory_order_relaxed);
        load_t out;
        out.blocks = now.blocks - m_taken.blocks;
        out.ns = now.ns - m_taken.ns;
        out.worst_ns = m_worst_ns.exchange(0, std::memory_order_relaxed);
        out.voices = m_sounding.load(std::memory_order_relaxed);
        out.peak = m_peak.exchange(0.0f, std::memory_order_relaxed);
        m_taken = now;
        return out;
    }

    u32 mixer_t::read_pcm(voice_t& voice, const voice_state_t& wish, f32* const* to, u32 count)
    {
        u32 done = 0;
        while (done < count)
        {
            if (voice.at >= wish.frames)
            {
                if (!wish.loop || wish.frames == 0) { break; }
                voice.at = 0;
            }
            const u32 n = static_cast<u32>(std::min<u64>(count - done, wish.frames - voice.at));
            from_pcm(wish.pcm + voice.at * wish.channels, wish.channels, n, to, done);
            voice.at += n;
            done += n;
        }
        return done;
    }

    void mixer_t::skip_pcm(voice_t& voice, const voice_state_t& wish, u32 count)
    {
        voice.at += count;
        voice.stale = true;
        if (voice.at <= wish.frames) { return; }
        if (wish.loop && wish.frames > 0) { voice.at %= wish.frames; }
        else
        {
            voice.past_end += static_cast<u32>(std::min<u64>(voice.at - wish.frames, count));
            voice.at = wish.frames;
        }
    }

    void mixer_t::mix_voice(voice_t& voice, const voice_state_t& wish, shared_t& shared)
    {
        if (wish.generation != voice.generation)
        {
            voice = {};
            voice.generation = wish.generation;
            voice.ended = false;
            voice.at = wish.start;
            voice.played = wish.start;
            voice.volume.start(wish.volume);
            voice.fade.start(wish.fade);
        }
        if (voice.ended) { return; }

        const auto end = [&]
        {
            voice.ended = true;
            shared.ended.store(voice.generation, std::memory_order_release);
        };

        const auto silent = [](const f32(&gain)[MAX_CHANNELS][MAX_CHANNELS])
        { return gain[0][0] == 0.0f && gain[0][1] == 0.0f && gain[1][0] == 0.0f && gain[1][1] == 0.0f; };

        const bool paused = wish.paused;
        if (paused && (voice.fresh || silent(voice.gain)))
        {
            if (wish.stop) { end(); }
            return;
        }

        voice.volume.follow(wish.volume);
        voice.fade.follow(wish.fade);
        const f32 bus = m_bus_levels[wish.bus];
        const auto level = [&] { return voice.volume.value * std::sin(voice.fade.value * HALF_PI) * bus; };
        if (voice.fresh)
        {
            voice.fresh = false;
            std::memcpy(voice.side, wish.gain, sizeof(voice.side));
            const f32 first = wish.soft_start ? 0.0f : level();
            for (u32 o = 0; o < MAX_CHANNELS; o++)
            {
                for (u32 c = 0; c < MAX_CHANNELS; c++) { voice.gain[o][c] = voice.side[o][c] * first; }
            }
            f32* window[MAX_CHANNELS] = {voice.window[0] + 1, voice.window[1] + 1};
            const u32 got = wish.pcm ? read_pcm(voice, wish, window, 3) : wish.decoder->read(window, 3, wish.loop);
            voice.past_end = 3 - got;
        }
        if (!paused)
        {
            voice.volume.advance();
            voice.fade.advance();
        }
        const f32 last = paused ? 0.0f : level();
        f32 gain[MAX_CHANNELS][MAX_CHANNELS];
        for (u32 o = 0; o < MAX_CHANNELS; o++)
        {
            for (u32 c = 0; c < MAX_CHANNELS; c++)
            {
                f32& side = voice.side[o][c];
                // the last step lands on it exactly
                side = m_state_due <= 1 ? wish.gain[o][c]
                                        : side + (wish.gain[o][c] - side) / static_cast<f32>(m_state_due);
                gain[o][c] = side * last;
            }
        }

        // NaN: MIN_PITCH
        const f64 pitch = wish.pitch > MIN_PITCH ? static_cast<f64>(std::min(wish.pitch, MAX_PITCH)) : MIN_PITCH;
        const u64 step = static_cast<u64>(pitch * FRACTION);
        const u64 position = voice.fraction + step * BLOCK;
        const u32 read = static_cast<u32>(position >> 32);
        const bool sounds = !silent(voice.gain) || !silent(gain);

        // an mp3 has to be decoded to move on
        if (!sounds && wish.pcm) { skip_pcm(voice, wish, read); }
        else
        {
            if (voice.stale)
            {
                voice.stale = false;
                for (u32 k = 0; k < 4; k++)
                {
                    const u64 back = 4 - k;
                    const bool wraps = voice.at < back;
                    if (wraps && !wish.loop) { continue; }
                    const u64 frame = wraps ? (voice.at + wish.frames * 4 - back) % wish.frames : voice.at - back;
                    f32* window[MAX_CHANNELS] = {voice.window[0], voice.window[1]};
                    from_pcm(wish.pcm + frame * wish.channels, wish.channels, 1, window, k);
                }
            }

            for (u32 c = 0; c < wish.channels; c++)
            {
                std::memcpy(m_source[c], voice.window[c], sizeof(voice.window[c]));
            }
            f32* to[MAX_CHANNELS] = {m_source[0] + 4, m_source[1] + 4};
            const u32 got = wish.pcm ? read_pcm(voice, wish, to, read) : wish.decoder->read(to, read, wish.loop);
            for (u32 c = 0; c < wish.channels; c++)
            {
                std::fill(to[c] + got, to[c] + read, 0.0f);
                std::memcpy(voice.window[c], m_source[c] + read, sizeof(voice.window[c]));
            }
            voice.past_end += read - got;

            if (sounds)
            {
                const bool as_is = voice.fraction == 0 && step == 1ull << 32;
                for (u32 c = 0; c < wish.channels; c++)
                {
                    const f32* in = m_source[c] + 1;
                    if (!as_is)
                    {
                        pitch_cubic(m_source[c], voice.fraction, step, m_pitched[c]);
                        in = m_pitched[c];
                    }
                    for (u32 o = 0; o < MAX_CHANNELS; o++)
                    {
                        if (voice.gain[o][c] == 0.0f && gain[o][c] == 0.0f) { continue; }
                        add(m_mix[o], in, voice.gain[o][c], gain[o][c]);
                    }
                }
                m_block_voices++;
            }
        }

        std::memcpy(voice.gain, gain, sizeof(gain));
        voice.fraction = static_cast<u32>(position);
        voice.played += read;
        shared.played.store(voice.played, std::memory_order_relaxed);
        const bool faded = wish.stop && voice.fade.left == 0 && voice.fade.value == 0.0f;
        if (voice.past_end >= 3 || faded) { end(); }
    }

    void mixer_t::limit()
    {
        f32 loudest = 0.0f;
        for (u32 c = 0; c < MAX_CHANNELS; c++)
        {
            for (u32 i = 0; i < BLOCK; i++) { loudest = std::max(loudest, std::abs(m_mix[c][i])); }
        }
        if (loudest <= CEILING && m_limit == 1.0f)
        {
            m_peak.store(std::max(m_peak.load(std::memory_order_relaxed), loudest), std::memory_order_relaxed);
            return;
        }

        // down at once, back up over RELEASE_SECONDS
        constexpr f32 RELEASE = 1.0f / (RELEASE_SECONDS * SAMPLE_RATE);
        f32 heard = 0.0f;
        for (u32 i = 0; i < BLOCK; i++)
        {
            const f32 sample = std::max(std::abs(m_mix[0][i]), std::abs(m_mix[1][i]));
            m_limit = std::min(m_limit + (1.0f - m_limit) * RELEASE, 1.0f);
            if (sample * m_limit > CEILING) { m_limit = CEILING / sample; }
            m_mix[0][i] *= m_limit;
            m_mix[1][i] *= m_limit;
            heard = std::max(heard, sample * m_limit);
        }
        if (m_limit > 0.9999f) { m_limit = 1.0f; }
        m_peak.store(std::max(m_peak.load(std::memory_order_relaxed), heard), std::memory_order_relaxed);
    }

    void mixer_t::mix(f32* out)
    {
        const u64 start = now_ns();
        const flush_denormals_t flush;
        if (m_newest.load(std::memory_order_relaxed) & FRESH)
        {
            m_reading = m_newest.exchange(m_reading, std::memory_order_acq_rel) & ~FRESH;
            const f32 age = static_cast<f32>(std::clamp(m_state_age, 1u, MAX_GLIDE));
            m_state_gap += (age - m_state_gap) * 0.25f;
            m_state_due = static_cast<u32>(m_state_gap + 0.5f);
            m_state_age = 0;
        }
        else if (m_state_due > 1) { m_state_due--; }
        m_state_age++;
        const mix_state_t& state = m_states[m_reading];

        for (u32 b = 0; b < MAX_BUSES; b++)
        {
            m_bus_volumes[b].follow(state.buses[b].volume);
            m_bus_volumes[b].advance();
            m_bus_levels[b] = m_bus_volumes[b].value * state.buses[b].gain;
        }
        for (u32 b = 1; b < MAX_BUSES; b++) { m_bus_levels[b] *= m_bus_levels[state.buses[b].into]; }

        std::memset(m_mix, 0, sizeof(m_mix));
        m_block_voices = 0;
        for (u32 i = 0; i < state.count; i++)
        {
            if (state.voices[i].generation == 0) { continue; }
            mix_voice(m_voices[i], state.voices[i], m_shared[i]);
        }
        limit();
        for (u32 i = 0; i < BLOCK; i++)
        {
            out[i * 2] = m_mix[0][i];
            out[i * 2 + 1] = m_mix[1][i];
        }

        const u64 ns = now_ns() - start;
        m_sounding.store(m_block_voices, std::memory_order_relaxed);
        m_ns.store(m_ns.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
        m_blocks.store(m_blocks.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        if (ns > m_worst_ns.load(std::memory_order_relaxed)) { m_worst_ns.store(ns, std::memory_order_relaxed); }
    }
} // namespace tau::audio
