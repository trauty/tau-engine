#include "tau/audio/resampler.h"

#include "tau/math.h"

#include <algorithm>
#include <cmath>

#if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #define TAU_AUDIO_AVX2 1
#endif

namespace tau::audio
{
    namespace
    {
        constexpr u32 PHASES = 256;
        constexpr u32 BASE_TAPS = 48;
        constexpr u32 PULL_FRAMES = 512;
        constexpr u32 NO_END = ~0u;
        constexpr f64 PI_F64 = 3.14159265358979323846;
        // Kaiser window: stopband about -90 dB
        constexpr f64 KAISER_BETA = 9.0;

        f64 bessel_i0(f64 x)
        {
            f64 sum = 1.0;
            f64 term = 1.0;
            for (u32 k = 1; k < 64 && term > sum * 1e-17; k++)
            {
                const f64 half = x / (2.0 * static_cast<f64>(k));
                term *= half * half;
                sum += term;
            }
            return sum;
        }

        // sums of the window times the coefficients between two table rows
        void convolve(const f32* row, u32 taps, f32 t, const f32* const* in, u32 channels, f32* sums)
        {
            const f32* next = row + taps;
#ifdef TAU_AUDIO_AVX2
            const __m256 blend = _mm256_set1_ps(t);
            __m256 sum[MAX_CHANNELS] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
            for (u32 k = 0; k < taps; k += 8)
            {
                const __m256 a = _mm256_loadu_ps(row + k);
                const __m256 b = _mm256_loadu_ps(next + k);
                const __m256 weight = _mm256_fmadd_ps(_mm256_sub_ps(b, a), blend, a);
                for (u32 c = 0; c < channels; c++)
                {
                    sum[c] = _mm256_fmadd_ps(_mm256_loadu_ps(in[c] + k), weight, sum[c]);
                }
            }
            for (u32 c = 0; c < channels; c++)
            {
                const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum[c]), _mm256_extractf128_ps(sum[c], 1));
                const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
                sums[c] = _mm_cvtss_f32(_mm_add_ss(pair, _mm_movehdup_ps(pair)));
            }
#else
            for (u32 c = 0; c < channels; c++) { sums[c] = 0.0f; }
            for (u32 k = 0; k < taps; k++)
            {
                const f32 weight = row[k] + (next[k] - row[k]) * t;
                for (u32 c = 0; c < channels; c++) { sums[c] += in[c][k] * weight; }
            }
#endif
        }
    } // namespace

    resampler_t::resampler_t(u32 channel_count, u32 source_rate) : channels(channel_count), rate(source_rate)
    {
        // a higher rate is low-passed on the way: a wider sinc in its frames
        const f64 ratio = static_cast<f64>(rate) / SAMPLE_RATE;
        const f64 widen = std::max(1.0, ratio);
        taps = BASE_TAPS * static_cast<u32>(std::ceil(widen));
        const f64 cutoff = 1.0 / widen;
        const f64 half = static_cast<f64>(taps) * 0.5;

        table.resize(static_cast<size_t>(PHASES + 1) * taps);
        const f64 window_scale = 1.0 / bessel_i0(KAISER_BETA);
        for (u32 p = 0; p <= PHASES; p++)
        {
            f32* row = table.data() + static_cast<size_t>(p) * taps;
            const f64 centre = half - 1.0 + static_cast<f64>(p) / PHASES;
            f64 sum = 0.0;
            for (u32 k = 0; k < taps; k++)
            {
                const f64 x = static_cast<f64>(k) - centre;
                const f64 edge = x / half;
                const f64 angle = PI_F64 * cutoff * x;
                const f64 sinc = std::abs(angle) < 1e-9 ? 1.0 : std::sin(angle) / angle;
                const f64 kaiser = bessel_i0(KAISER_BETA * std::sqrt(std::max(0.0, 1.0 - edge * edge))) * window_scale;
                row[k] = static_cast<f32>(sinc * kaiser);
                sum += static_cast<f64>(row[k]);
            }
            for (u32 k = 0; k < taps; k++) { row[k] = static_cast<f32>(static_cast<f64>(row[k]) / sum); }
        }

        for (u32 c = 0; c < channels; c++) { window[c].resize(taps + PULL_FRAMES); }
        pulled.resize(static_cast<size_t>(PULL_FRAMES) * channels);
        reset();
    }

    void resampler_t::reset()
    {
        // silence before the first frame, which sits under the sinc's middle
        at = 0;
        phase = 0;
        filled = taps / 2 - 1;
        end = NO_END;
        for (u32 c = 0; c < channels; c++) { std::fill(window[c].begin(), window[c].end(), 0.0f); }
    }

    void resampler_t::refill(pull_fn_t pull, void* user)
    {
        const u32 kept = filled - at;
        for (u32 c = 0; c < channels; c++) { std::copy_n(window[c].begin() + at, kept, window[c].begin()); }
        if (end != NO_END) { end -= std::min(end, at); }
        at = 0;
        filled = kept;

        const u32 space = std::min(static_cast<u32>(window[0].size()) - filled, PULL_FRAMES);
        const u32 got = end == NO_END ? pull(user, pulled.data(), space) : 0;
        for (u32 c = 0; c < channels; c++)
        {
            f32* to = window[c].data() + filled;
            for (u32 i = 0; i < got; i++) { to[i] = pulled[static_cast<size_t>(i) * channels + c]; }
            std::fill(to + got, to + space, 0.0f);
        }
        if (got < space && end == NO_END) { end = filled + got; }
        filled += space;
    }

    u32 resampler_t::read(pull_fn_t pull, void* user, f32* const* out, u32 count)
    {
        for (u32 i = 0; i < count; i++)
        {
            if (at + taps > filled) { refill(pull, user); }
            if (end != NO_END && at + taps / 2 - 1 >= end) { return i; }

            const f32 row = static_cast<f32>(phase) * (static_cast<f32>(PHASES) / SAMPLE_RATE);
            const u32 index = std::min(static_cast<u32>(row), PHASES - 1);
            const f32* in[MAX_CHANNELS] = {window[0].data() + at, channels > 1 ? window[1].data() + at : nullptr};
            f32 sums[MAX_CHANNELS];
            convolve(table.data() + static_cast<size_t>(index) * taps, taps, row - static_cast<f32>(index), in,
                     channels, sums);
            for (u32 c = 0; c < channels; c++) { out[c][i] = sums[c]; }

            phase += rate;
            at += phase / SAMPLE_RATE;
            phase %= SAMPLE_RATE;
        }
        return count;
    }
} // namespace tau::audio
