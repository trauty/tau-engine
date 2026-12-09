#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

// what a ray hit's lighting reads (tau_hit_light.slang, tau_reflection_hit.slang): one list for every pass that
// shades hits, so a new read there is one edit here
namespace tau::renderer::hit_light
{
    // the scene tables, the GI's cache and irradiance (its sky SH included), the sky, the lights, both shadow kinds,
    // the medium, and v's cascades and decals (the world passes' v: the main view)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w, const frame::view_targets_t& v);
} // namespace tau::renderer::hit_light
