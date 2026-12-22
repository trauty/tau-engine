#pragma once

#include "tau/defines.h"

#include <vector>

namespace tau::audio
{
    // what is mixed and heard
    constexpr u32 SAMPLE_RATE = 48000;
    constexpr u32 MAX_CHANNELS = 2;

    // any rate to SAMPLE_RATE through a windowed sinc; read() allocates nothing
    struct TAU_ENGINE_API resampler_t
    {
        static constexpr u32 MIN_RATE = 4000;
        static constexpr u32 MAX_RATE = 192000;

        // the source's next interleaved frames, fewer only at its end
        using pull_fn_t = u32 (*)(void* user, f32* frames, u32 count);

        resampler_t(u32 channel_count, u32 source_rate);

        // a channel each; fewer than count only at the end
        u32 read(pull_fn_t pull, void* user, f32* const* out, u32 count);
        // as new: the source starts somewhere else
        void reset();

      private:
        void refill(pull_fn_t pull, void* user);

        u32 channels = 0;
        u32 rate = 0;
        // source frames under the sinc
        u32 taps = 0;
        // PHASES + 1 rows of taps
        std::vector<f32> table;
        // per channel the source frames around the next output
        std::vector<f32> window[MAX_CHANNELS];
        std::vector<f32> pulled;
        // the sinc's first frame in window
        u32 at = 0;
        // past it, in 1 / SAMPLE_RATE of a source frame: exact for every rate
        u32 phase = 0;
        u32 filled = 0;
        // the source's end in window, NO_END while it goes on
        u32 end = 0;
    };
} // namespace tau::audio
