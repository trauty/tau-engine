#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the directional light's PCSS visibility in passes of its own (dir_light_shadow_filter.slang): per pixel with rotated
// taps, a short temporal history, optionally an edge-aware blur (with the cascades and shadows.dir_light_filter PCSS);
// the directional light visibility debug view in every mode
namespace tau::renderer::dir_light_shadow_filter
{
    void init();
    void shutdown();

    // after the producers that run before the lighting (the G-buffer as they left it): sets t.dir_light.vis
    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view,
               frame::debug_view_e debug_view);
    bool is_view(frame::debug_view_e view);
} // namespace tau::renderer::dir_light_shadow_filter
