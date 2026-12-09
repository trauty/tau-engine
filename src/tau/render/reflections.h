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

    // after the screen GI, before the lighting: v.reflections; nothing when off
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v);
    // a lighting pass reading them
    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& v);
    // after compile: the threshold in the view's globals (the lighting's blend, the decal lights' highlight fade)
    void fill_globals(const frame::view_targets_t& v, gpu::GlobalData& globals);

    // after the lighting: the debug view into a target of its own that the later passes read as v.scene_color
    void view(graph::graph_t& g, frame::view_targets_t& v);
} // namespace tau::renderer::reflections
