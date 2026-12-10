#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the ground-truth path tracer (path_trace.slang), the debug view PATH_TRACED in place of the lit image: one sample per
// pixel and frame summed per view until debug.pt.max_samples, started over on any change to the view, the scene's
// tables, materials, sky, directional light, fog, settings or the pipeline. The fog (volumetrics.h's medium) and the
// transparent domain (thin glass) are traced too
namespace tau::renderer::path_trace
{
    void init();
    void shutdown();

    // the view's next sample, the mean x exposure into v.scene_color (its history's restart starts the sum over);
    // false: nothing written (no scene)
    bool build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v,
               const render_scene_t* scene);
    // after execute (also when the view graph did not run): a sample that did not trace is traced again
    void commit(const graph::graph_t& g);

    // the next sample starts every view's sum over (measure::start)
    void restart();

    struct stats_t
    {
        bool valid = false;
        // in the view's mean after the last frame
        u32_t samples = 0;
        u32_t max_samples = 0;
        // the view's accumulation started over since start
        u32_t resets = 0;
    };
    // the view's, after its last traced frame
    TAU_ENGINE_API stats_t stats(u32_t view_hash = frame::MAIN_VIEW);
    // stats provider
    void write_stats(u32_t view_hash, stats::sink_t& out);
} // namespace tau::renderer::path_trace
