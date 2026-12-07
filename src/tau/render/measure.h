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
        // repeatable runs with other noise: offsets the screen noise in time (not the gather's pick) and seeds the
        // GI's ray rotations at start(); 0: the default sequence
        u32_t noise_seed = 0;
        // SMAA's edges and blend read this sampled image (RGBA8, the display image's size, encoded) instead of the
        // display image; BINDLESS_NULL_HANDLE: off
        u32_t smaa_input = BINDLESS_NULL_HANDLE;
        // >= 0: TAA's history starts over this many frames after start(), its first 64 frames then weigh alike
        // (1 / n), nothing is clipped, and the mean is held: a still view's jittered frames averaged, the limit of
        // TAA's history (a window after the load and the GI's fade-in); -1: off
        i32 taa_accumulate_from = -1;
    };

    TAU_ENGINE_API void set(const switches_t& switches);
    TAU_ENGINE_API const switches_t& get();

    // a measurement starts, the counted frames do not depend on how long the load before took: the screen noise,
    // the jitter and the path tracer's samples start over, every view is cut (its histories and exposure), and the
    // world-side state takes its reset path at the next frame (the GI's data and ray sequence, reflection probes,
    // local shadow atlas, directional cascade cache and stagger, the cull's Hi-Z, the dense fog's time). TAA's
    // accumulate window counts from here
    TAU_ENGINE_API void start();
    // frames rendered since start(), this frame's index while it builds
    TAU_ENGINE_API u32_t frames_since_start();
} // namespace tau::renderer::measure
