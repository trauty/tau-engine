#include "aa.h"

#include <cmath>

namespace tau::renderer::aa
{
    vec2 jitter(aa_mode_e mode, u64_t frame_number, u32_t noise_index)
    {
        switch (mode)
        {
        // SMAA's two T2x positions, its subsample indices follow the sign (smaa.cpp)
        case aa_mode_e::SMAA_T2X: return (frame_number & 1u) != 0u ? vec2(-0.25f, -0.25f) : vec2(0.25f, 0.25f);
        case aa_mode_e::TAA:
        {
            // R2: the plastic number's additive recurrence, well spread over any run of frames
            const f64 n = static_cast<f64>(noise_index);
            const f64 x = 0.5 + n * 0.75487766624669276;
            const f64 y = 0.5 + n * 0.56984029099805327;
            return vec2(static_cast<f32>(x - std::floor(x)) - 0.5f, static_cast<f32>(y - std::floor(y)) - 0.5f);
        }
        default: return {};
        }
    }
} // namespace tau::renderer::aa
