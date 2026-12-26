#include "aa.h"

#include "tau/render/post/fsr3.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::aa
{
    vec2 jitter(aa_mode_e mode, u32 index, f32 render_scale)
    {
        switch (mode)
        {
        // SMAA's two T2x positions, its subsample indices follow the sign (smaa.cpp)
        case aa_mode_e::SMAA_T2X: return (index & 1u) != 0u ? vec2(-0.25f, -0.25f) : vec2(0.25f, 0.25f);
        case aa_mode_e::TAA:
        {
            // R2: the plastic number's additive recurrence, well spread over any run of frames
            const f64 n = static_cast<f64>(index);
            const f64 x = 0.5 + n * 0.75487766624669276;
            const f64 y = 0.5 + n * 0.56984029099805327;
            return vec2(static_cast<f32>(x - std::floor(x)) - 0.5f, static_cast<f32>(y - std::floor(y)) - 0.5f);
        }
        case aa_mode_e::FSR3: return fsr3::jitter(index, render_scale);
        default: return {};
        }
    }

    VkExtent2D render_extent(aa_mode_e mode, f32 render_scale, VkExtent2D output)
    {
        if (!upscales(mode) || render_scale >= 1.0f || output.width == 0 || output.height == 0) { return output; }
        const f32 scale = std::max(render_scale, 0.01f);
        return {std::max(1u, static_cast<u32>(std::lround(static_cast<f32>(output.width) * scale))),
                std::max(1u, static_cast<u32>(std::lround(static_cast<f32>(output.height) * scale)))};
    }

    VkExtent2D lod_extent(aa_mode_e mode, VkExtent2D render, VkExtent2D output)
    {
        // the jitter takes a new sample every frame: a level finer (AMD's bias) and the sum over the frames filters it
        if (mode == aa_mode_e::TAA) { return {render.width * 2u, render.height * 2u}; }
        if (!upscales(mode)) { return render; }
        const u32 f = mode == aa_mode_e::FSR3 ? 2u : 1u;
        return {output.width * f, output.height * f};
    }
} // namespace tau::renderer::aa
