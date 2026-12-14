#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau { struct texture_t; } // namespace tau

namespace tau::renderer { struct render_scene_t; }

// the environment's HDRI on the GPU: its GGX-prefiltered cube and L2 SH (sky.slang), renderer-owned by the texture's
// guid and derived again only when the texture is new or reloaded; rotation and intensity apply at lookup
// (tau_sky.slang)
namespace tau::renderer::sky
{
    void init();
    void shutdown();

    // a world's sky between frames: the frame keeps one per world it draws
    struct state_t
    {
        // the HDRI as resolve picked it (null: the constant sky)
        const texture_t* texture = nullptr;
        u64 guid = 0;
        VkImage image = VK_NULL_HANDLE;
        // a new source, or data its readers saw unwritten
        u64 version = 1;
        // this frame's derive (0: none) and its passes
        u32 derive_key = 0;
        graph::pass_h derive_passes[2];
    };

    // at the frame's start, before the lighting inputs: the world's sky (the HDRI, or the constant sky while it loads,
    // is not a cube or its kernels build)
    void resolve(state_t& s, const render_scene_t* rs);
    // after the scene's build, before any lit pass: the resolved HDRI's derived data into w.sky (invalid: the constant
    // sky), shared by the worlds showing the same HDRI
    void build(graph::graph_t& g, frame::world_targets_t& w, state_t& s, const render_scene_t* rs);
    // after execute (also when the view graph did not run): a derive that did not run is derived again
    void commit(const graph::graph_t& g, state_t& s);
    // a pass that reads the sky through tau_sky.slang
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::sky_t& sky);
    // a shaded view with nothing drawn: the sky into scene_color
    void background(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v);
    // after compile: the sky's ids in a view's globals (sky_radiance is the world's)
    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals);

    // the frame's world's
    struct stats_t
    {
        // derived since start, any world
        u32 derives = 0;
        bool hdri = false;
        u32 source_size = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::sky
