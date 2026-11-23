#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// one primary ray per pixel through the world's TLAS: hit distance, geometric normal, instance; raw values (no post)
namespace tau::renderer::ray_view
{
    void init();
    void shutdown();

    TAU_ENGINE_API bool is_ray_view(frame::debug_view_e view);
    // the view's rays into t.scene_color, t.ray_hits, t.ray_masked and t.ray_instance; nothing without ray queries or a
    // TLAS
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               frame::debug_view_e view);
} // namespace tau::renderer::ray_view
