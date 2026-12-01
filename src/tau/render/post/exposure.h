#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

#include <span>

// a view's pre-exposure: every lit target holds radiance x exposure, so daylight and night fit half floats; frame N
// shades with N-1's, history readers rescale by exposure / prev_exposure. Auto exposure meters the lit HDR and adapts
// on the GPU (exposure.slang); the next frame's start copies the result into its views' globals, no readback
namespace tau::renderer::exposure
{
    void init();
    void shutdown();

    // 2^compensation / (1.2 x 2^EV100), the saturation based sensitivity
    TAU_ENGINE_API f32 from_ev100(f32 ev100, f32 compensation);

    struct values_t
    {
        f32 exposure = 1.0f;
        f32 prev_exposure = 1.0f;
        // the main view's exposure as the CPU last knew it, for decisions that may lag (the GI's world exposure): a
        // restart's start value, then each completed frame's since the restart or the main view's change
        f32 latest = 1.0f;
    };

    // once per frame for the main view, before any pass reads the globals: what the CPU writes into them. A restart
    // (or a state the graph freed) starts from the profile; otherwise a pass copies last frame's result over them in
    // every view's globals (globals: the GlobalData buffer, offsets: this frame's views in it)
    values_t begin(graph::graph_t& g, u32_t view_hash, const view_profile_t& profile, bool restart, VkBuffer globals,
                   std::span<const u32_t> offsets);

    // after the lit HDR's last writer, before post: the histogram (auto, measure), the adaptation, a restart's
    // rescale; luminance: the debug view over the HDR
    void build(graph::graph_t& g, const frame::targets_t& t, bool measure, bool luminance);

    // > 0: every view's multiplier, whatever its profile (the reference diffs' 1 / k); 0: off
    TAU_ENGINE_API void set_override(f32 multiplier);

    struct stats_t
    {
        bool valid = false;
        bool is_auto = false;
        // the next frame's
        f32 exposure = 1.0f;
        f32 ev100 = 0.0f;
        f32 target = 0.0f;
        // the auto range and the metered band (fractions)
        f32 min_ev100 = 0.0f;
        f32 max_ev100 = 0.0f;
        f32 meter_low = 0.0f;
        f32 meter_high = 1.0f;
        u32_t samples = 0;
        u32_t bins[256] = {};
    };
    // the main view's, from the newest completed frame
    TAU_ENGINE_API const stats_t& stats();
} // namespace tau::renderer::exposure
