#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// the directional light cascades (dir_light_shadows.slang): the visible depth range, the fit on the GPU, then per
// cascade the geometry culling in cascade mode and its casters into a quadrant of one depth atlas; cascades whose
// projection holds and whose casters did not change keep their quadrant
namespace tau::renderer::dir_light_shadows
{
    void init();
    void shutdown();

    // after the visibility buffer, before the lighting; fills t.dir_light when the scene's directional light casts
    // cascades. reset: a cut or a load, every cascade renders
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const frame::render_view_t& view,
               frame::debug_view_e debug_view, bool reset);
    // the next build fits and renders every cascade, the stagger counts from 0 (measure::start)
    void restart();
    // after execute (also when the view graph did not run): cascades that did not render are fitted and drawn again
    void commit(const graph::graph_t& g);
    // after compile, before execute: the cascade fields and TAU_DIR_LIGHT_MAPS
    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals);
    // what reads the cascades (the lighting)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t::dir_light_t& dir_light);
} // namespace tau::renderer::dir_light_shadows
