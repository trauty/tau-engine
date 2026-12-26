#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

#include <span>

// a view's pre-exposure: every lit target holds radiance x exposure, so daylight and night fit half floats; frame N
// shades with N-1's, history readers rescale by exposure / prev_exposure. Auto exposure meters the lit HDR and adapts
// on the GPU (exposure.slang); the next frame's start copies the result into its views' globals, no readback
namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer::exposure
{
    void init();
    void shutdown();

    // what the CPU writes into the view's globals: the profile's start, which the GPU's copy replaces with last frame's
    // result unless the view restarts
    struct values_t
    {
        f32 exposure = 1.0f;
        f32 prev_exposure = 1.0f;
        // the main view's exposure as the CPU last knew it, for decisions that may lag (the GI's world exposure): a
        // restart's start value, then each completed frame's since the restart or the main view's change
        f32 latest = 1.0f;
    };

    // once per frame for each view, before any other pass of the view graph: what the CPU writes into its globals. A
    // restart (or a state the graph freed) starts from the profile; otherwise a pass copies last frame's result over
    // them (globals: the GlobalData buffer, offsets: the view's slot, its overlays' copy and the main view's regions',
    // at most 2 + TAU_REGIONS_MAX). main: the frame's main view, whose readback sets values_t.latest
    values_t begin(graph::graph_t& g, u32 view_hash, bool main, const view_profile_t& profile, bool restart,
                   VkBuffer globals, std::span<const u32> offsets);

    // after the lit HDR's last writer, before post: the histogram (measure) and the adaptation (auto); luminance: the
    // debug view into a target of its own that becomes v.scene_color (the lit image stays the next frame's screen
    // reuse)
    void build(graph::graph_t& g, frame::view_targets_t& v, bool measure, bool luminance);

    // after the anti-aliasing: a metered restart's HDR at the snapped exposure, in a target of its own; every history
    // (the anti-aliasing's too) keeps this frame's exposure, which the next frame's prev_exposure rescales from.
    // Otherwise hdr itself
    graph::image_h rescale(graph::graph_t& g, u32 view_hash, graph::image_h hdr);

    // after execute (also when the view graph did not run): a frame that left the state between frames restarts the
    // next one; a readback not made is not collected
    void commit(const graph::graph_t& g);

    struct stats_t
    {
        bool valid = false;
        bool is_auto = false;
        // the next frame's
        f32 exposure = 1.0f;
        f32 ev100 = 0.0f;
        f32 target = 0.0f;
        // the picture's mean light, nits (its brightest 1 % clamped; also with a fixed exposure), 0: none measured yet
        f32 light = 0.0f;
        // the auto range and the metered band (fractions)
        f32 min_ev100 = 0.0f;
        f32 max_ev100 = 0.0f;
        f32 meter_low = 0.0f;
        f32 meter_high = 1.0f;
        u32 samples = 0;
        u32 bins[256] = {};
    };
    // the view's, from the newest completed frame
    TAU_ENGINE_API stats_t stats(u32 view_hash);
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::exposure
