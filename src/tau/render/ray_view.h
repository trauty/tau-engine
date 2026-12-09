#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// one primary ray per pixel through the world's TLAS: hit distance, geometric normal, instance, the hit's material; raw
// values (no post)
namespace tau::renderer::ray_view
{
    void init();
    void shutdown();

    bool is_ray_view(frame::debug_view_e view);
    // the view's ray debug view into v.scene_color; nothing without a TLAS
    void build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v,
               const render_scene_t* scene);
} // namespace tau::renderer::ray_view
