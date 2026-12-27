#pragma once

#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }
namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// the directional light cascades (dir_light_shadows.slang), per view: each holds everything around the camera up to its
// reach (shadows.first_cascade, the last one the shadow distance), so a shadow is as sharp wherever the camera looks.
// Drawn into its tile of the view's depth atlas once the camera left its margin or the light turned, and where a
// caster in it changed; the others record nothing. A view region (regions.h) reads a set of its own
// (shadows.region_cascades; off: the view's, a ray outside them) around its camera: in a slot its chain of links keeps
// (another chain takes it over, an idle one gives its atlas back), none for a region the last count read back found
// empty (a ray; the medium reads the view's)
namespace tau::renderer::dir_light_shadows
{
    void init();
    void shutdown();

    // after the visibility buffer, before the lighting; fills v.dir_light when the scene's directional light casts
    // cascades. A view without a valid history (a cut, a load) renders every cascade
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v,
               const render_scene_t* scene);
    // every view's next build draws every cascade, the stagger counts from 0 (measure::start)
    void restart();
    // after execute (also when the view graph did not run): cascades that did not render are drawn again
    void commit(const graph::graph_t& g);
    // after compile, before execute: the cascade fields and TAU_DIR_LIGHT_MAPS, the view regions' own
    // (shadows.region_cascades)
    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& v, gpu::GlobalData& globals);
    // a view region's globals (region: its id): its own cascades where it has them, for the passes in its world (its
    // casters' cull and draws)
    void fill_region_globals(const graph::graph_t& g, const frame::view_targets_t& v, u32 region,
                             gpu::GlobalData& globals);
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
    // what reads the cascades (the lighting)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t::dir_light_t& dir_light);
} // namespace tau::renderer::dir_light_shadows
