#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// the world light grid (light_grid.slang): the point/spot lights binned into camera-centred cascades around the main
// view, rebuilt every frame
namespace tau::renderer::light_grid
{
    void init();
    void shutdown();

    // after the scene's tables, before any reader: into t.lights (count 0: no local lights, the readers skip them)
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center,
               u32_t view_hash);

    // at record time
    gpu::LightRefs refs(const graph::graph_t& g, const frame::targets_t::lights_t& l);
    // a reader's pass
    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t::lights_t& l);

    // the slots the newest build walked (0: none); its cells' stats: world_grid::stats(LIGHTS)
    TAU_ENGINE_API u32_t slots();
} // namespace tau::renderer::light_grid
