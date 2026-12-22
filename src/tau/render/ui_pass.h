#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

// what ui::draw submitted, over each view's output (tau/ui/draw_list.h)
namespace tau::renderer::ui_pass
{
    void init();
    void shutdown();
    // at the start of a render, drawn or not: what was submitted since the last one is this frame's
    void begin_frame();
    // what was submitted for a canvas, over its cleared image
    void build_canvas(graph::graph_t& g, u32 target_hash, VkExtent2D extent, graph::image_h image);
} // namespace tau::renderer::ui_pass
