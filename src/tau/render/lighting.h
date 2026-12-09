#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the lit HDR: cs_direct_light shades the G-buffer into the view's scene_color, pre-exposed (direct_light.slang)
namespace tau::renderer::lighting
{
    void init();
    void shutdown();
    // the area lights' LTC table (GlobalData.ltc_lut)
    u32_t ltc_lut();

    // the view's lit image into v.scene_color; false: no G-buffer this frame, v.scene_color is left to the caller
    bool build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v);
} // namespace tau::renderer::lighting
