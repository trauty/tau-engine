#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

// reflections (reflect.slang): below the roughness threshold a GGX visible-normal ray per scale^2 pixel block (the
// pixel cycling through the block), traced: its radiance from last frame's lit image where the hit is on screen, the
// radiance cache where the ray's footprint is wider than a cell, else the hit shaded (tau_reflection_hit.slang). SSR
// marches it through this frame's closest-depth pyramid (hiz.h) instead and takes last frame's lit image at a hit,
// the specular ambient where the screen doesn't know; hybrid traces the ray there. Resolved at full resolution by each
// pixel's lobe over the rays around it and blended into a pre-exposed history over seconds through the reflected
// point's reprojection. The lighting blends them over the specular ambient. The main view only; independent of the GI
namespace tau::renderer::reflections
{
    void init();
    void shutdown();

    // after the screen GI, before the lighting: t.reflections; nothing when off
    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view);
    // the history freed now (reflections off); not in a frame that builds it
    void release(graph::graph_t& g);
    // a lighting pass reading them
    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t);
    // after compile: the threshold in a view's globals (the lighting's blend, the decal lights' highlight fade)
    void fill_globals(const frame::targets_t& t, gpu::GlobalData& globals);

    // the views keep the lighting: it is the next frame's screen reuse
    bool is_view(frame::debug_view_e view);
    // a view written as display colours (no exposure, no tone mapping)
    bool is_raw_view(frame::debug_view_e view);
    // after the lighting: the view into a target of its own that the later passes read as t.scene_color
    void view(graph::graph_t& g, frame::targets_t& t, u32_t view_hash, frame::debug_view_e view);
} // namespace tau::renderer::reflections
