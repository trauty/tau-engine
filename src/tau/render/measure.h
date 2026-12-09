#pragma once

#include "tau/defines.h"

#include <string>
#include <string_view>
#include <vector>

// measurement runs (the runner, self-tests): switches that pin or bend one thing so a run compares against its own
// repeats or another build, and readouts that only measurements need; all off by default, none a graphics setting
namespace tau::renderer::measure
{
    struct switches_t
    {
        // > 0: every view's exposure multiplier, whatever its profile (a pinned exposure: views whose metering
        // differs, such as the raster and the path tracer, pre-expose alike)
        f32 exposure_mult = 0.0f;
        // > 0: the histories size their frame counts for this rate whatever the frame time
        f32 history_rate = 0.0f;
        // repeatable runs with other noise: offsets the screen noise in time (not the gather's pick) and seeds the
        // GI's ray rotations at start(); 0: the default sequence
        u32_t noise_seed = 0;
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

    // the screen GI history's frame cap this frame (0 before the GI ran)
    TAU_ENGINE_API f32 gi_history_frames();

    struct shader_stat_t
    {
        // the driver's name: RADV "VGPRs", "Spilled SGPRs", ...; others their own
        std::string name;
        // integers, floats and booleans (0 / 1) alike
        f64 value = 0.0;
    };

    struct shader_stats_t
    {
        // path:entry<class>
        std::string kernel;
        // the driver's name for one compiled stage of it
        std::string executable;
        std::vector<shader_stat_t> stats;
    };

    // the compiler's statistics of every built pipeline, per executable, sorted by kernel; filter: a part of the
    // kernel's name (empty: all). Empty unless the engine started with engine_config_t::shader_stats
    TAU_ENGINE_API std::vector<shader_stats_t> shader_stats(std::string_view filter);
} // namespace tau::renderer::measure
