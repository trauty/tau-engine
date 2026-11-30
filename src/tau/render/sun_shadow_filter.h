#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the sun's PCSS visibility in passes of its own (sun_shadow_filter.slang): per pixel with rotated taps, a short
// temporal history, optionally an edge-aware blur (with the cascades and shadows.sun_filter PCSS); the sun visibility
// debug view in every mode
namespace tau::renderer::sun_shadow_filter
{
    void init();
    void shutdown();

    // after the producers that run before the lighting (the G-buffer as they left it): sets t.sun.vis
    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view,
               frame::debug_view_e debug_view);
    bool is_view(frame::debug_view_e view);
} // namespace tau::renderer::sun_shadow_filter
