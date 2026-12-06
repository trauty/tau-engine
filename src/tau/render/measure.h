#pragma once

#include "tau/defines.h"
#include "tau/rhi/renderer_constants.h"

// switches for measurement runs (the runner, self-tests): each pins or bends one thing so a run compares against a
// fixed reference or against its own repeats; all off by default, none of them a graphics setting
namespace tau::renderer::measure
{
    struct switches_t
    {
        // > 0: every view's exposure multiplier, whatever its profile (the reference diffs' 1 / k)
        f32 exposure_mult = 0.0f;
        // scales the HDR into the final pass, after the exposure (a fixed display EV over a pinned exposure)
        f32 display_gain = 1.0f;
        // > 0: the histories size their frame counts for this rate whatever the frame time
        f32 history_rate = 0.0f;
        // repeatable runs with other noise, set once before the first frame: offsets the screen noise in time (not the
        // gather's pick) and mixes the seed into the GI's ray rotations; 0: the default sequence
        u32_t noise_seed = 0;
        // SMAA's edges and blend read this sampled image (RGBA8, the display image's size, encoded) instead of the
        // display image; BINDLESS_NULL_HANDLE: off
        u32_t smaa_input = BINDLESS_NULL_HANDLE;
        // TAA: a start's first 64 frames weigh alike (1 / n), nothing is clipped, then the mean is held: a still view's
        // jittered frames averaged, the limit of TAA's history
        bool taa_accumulate = false;
    };

    TAU_ENGINE_API void set(const switches_t& switches);
    TAU_ENGINE_API const switches_t& get();

    // the screen noise's frame counter (GlobalData.noise_frame) starts over: repeatable runs
    TAU_ENGINE_API void restart_noise();
} // namespace tau::renderer::measure
