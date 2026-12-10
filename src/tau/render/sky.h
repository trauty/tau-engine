#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the environment's HDRI on the GPU: its GGX-prefiltered cube and L2 SH (sky.slang), renderer-owned by the texture's
// guid and derived again only when the texture is new or reloaded; rotation and intensity apply at lookup
// (tau_sky.slang)
namespace tau::renderer::sky
{
    void init();
    void shutdown();

    // at the frame's start, before the lighting inputs: the frame's sky (the HDRI, or the constant sky while it loads,
    // is not a cube or its kernels build)
    void resolve(const render_scene_t* rs);
    // after the scene's build, before any lit pass: the resolved HDRI's derived data into w.sky (invalid: the constant
    // sky)
    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* rs);
    // after execute (also when the view graph did not run): a derive that did not run is derived again
    void commit(const graph::graph_t& g);
    // a pass that reads the sky through tau_sky.slang
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::sky_t& sky);
    // a shaded view with nothing drawn: the sky into scene_color
    void background(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v);
    // after compile: the sky's ids in a view's globals (sky_radiance is the frame's)
    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals);

    // changes with the sky's source (texture, reload, constant) and when its derive did not run
    u64_t version();

    struct stats_t
    {
        // derived since start
        u32_t derives = 0;
        bool hdri = false;
        u32_t source_size = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32_t view_hash, stats::sink_t& out);
} // namespace tau::renderer::sky
