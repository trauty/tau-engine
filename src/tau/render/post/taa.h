#pragma once

#include "tau/defines.h"
#include "tau/render/post/aa.h"
#include "tau/rhi/graph.h"

// temporal anti-aliasing on the pre-exposed HDR, before the HDR effects (taa.slang): the projection walks the R2
// sequence (aa::jitter), each frame's pixel is reconstructed from its 3x3 jittered samples and blended into a history
// reprojected by the motion (closest depth of the 3x3), clipped to the neighbourhood's colour spread; a disocclusion
// (off screen, or last frame's depth elsewhere) starts the pixel over. The history is the output (RGBA16F, the sample
// count in alpha), per view, rescaled by the exposure's change
namespace tau::renderer::taa
{
    void init();
    void shutdown();

    // the anti-aliased HDR; hdr itself in the other modes (the history is freed then)
    graph::image_h build(graph::graph_t& g, graph::image_h hdr, const aa::view_t& view);
} // namespace tau::renderer::taa
