#pragma once

#include "tau/defines.h"
#include "tau/render/post/aa.h"
#include "tau/rhi/graph.h"

// SMAA on the display image, between the final pass and the display effects (smaa.slang, smaa_t2x.slang; the vendored
// shader in assets/shaders/smaa, its tables in include/smaa). 1x: luma edges on the encoded image, blended along
// them. T2x: the projection alternates two sub-pixel offsets (aa::jitter), each frame is blended as 1x and resolved
// with last frame's, reprojected by the motion and weighted down where the motion changed
namespace tau::renderer::smaa
{
    // the area and search tables, the kernels
    void init();
    void shutdown();

    // the anti-aliased display image (RGB10A2, sRGB-encoded); the display image itself in the modes without SMAA
    // (T2x's pair is freed then). T2x reads the view's motion, jitter (its subsample indices) and history
    graph::image_h build(graph::graph_t& g, graph::image_h display, const aa::view_t& view);

    // a measurement switch: the edges and the blend read this sampled image (RGBA8, the display image's size, encoded)
    // instead of the display image (the runner's --smaa-input); BINDLESS_NULL_HANDLE: off
    TAU_ENGINE_API void set_input_override(u32_t sampled_id);
} // namespace tau::renderer::smaa
