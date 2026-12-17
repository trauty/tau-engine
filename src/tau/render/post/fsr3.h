#pragma once

#include "tau/defines.h"
#include "tau/render/post/aa.h"
#include "tau/rhi/graph.h"

// AMD FSR 3.1's upscaler (assets/shaders/fsr3: the SDK's MIT shader headers behind tau's bindless callbacks) as the
// anti-aliasing's temporal resolve on the pre-exposed HDR, in TAA's place: its seven passes (input preparation, the
// luma and shading change pyramids, shading change, reactivity, luma instability, accumulation) as the SDK's host
// code schedules them, its histories per view (persistent pairs), a reset on the view's cuts. It upscales from the
// render size (the input's) to the view's output size. Where transparent surfaces drew, AMD's generated reactive mask
// (their change to the image) goes first; with a sharpness, RCAS (FSR 1's) writes the output from the accumulation
namespace tau::renderer::fsr3
{
    void init();
    void shutdown();

    // FSR's sub-pixel sequence: Halton (2, 3) over its phase count (8 x the upscale ratio squared), centred
    vec2 jitter(u32 index, f32 render_scale);

    // the resolved HDR at view.output; hdr itself in the other modes (its histories are freed then)
    graph::image_h build(graph::graph_t& g, graph::image_h hdr, const aa::view_t& view);
} // namespace tau::renderer::fsr3
