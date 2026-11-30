#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// the lit HDR: cs_direct_light shades the G-buffer into t.scene_color, pre-exposed (direct_light.slang)
namespace tau::renderer::lighting
{
    void init();
    void shutdown();
    // the area lights' LTC table (GlobalData.ltc_lut)
    u32_t ltc_lut();

    // false: no G-buffer this frame, t.scene_color is left to the caller
    bool build(graph::graph_t& g, const frame::targets_t& t, u32_t view_hash);
} // namespace tau::renderer::lighting
