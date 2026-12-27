#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/render/scene.h"
#include "tau/rhi/graph.h"

// the simulated fog volumes (fog_volume_t, mode SIMULATED; fog_sim.slang): air and fog in a grid of cells over the
// box, a fixed number of steps a second by the world's clock (paused with it, started over with Play and a load).
// What stands in the way are rays between the cells: all of them once, then a share with every step. Every volume of
// a frame in one pass; volumetrics.h bakes and draws the density
namespace tau::renderer::fog_sim
{
    void init();
    void shutdown();
    // every volume starts over
    void restart();

    void begin_frame();
    struct state_t
    {
        // it moved on this frame
        bool stepped = false;
        // seconds it has run
        f64 time = 0.0;
    };
    // slot: the volume's from frame to frame; eye: the main view's
    state_t add(graph::graph_t& g, const render_scene_t& scene, const render_scene_t::dense_volume_t& v, u32 slot,
                const volumetric_settings_t& s, std::span<const gpu::ForceField> fields, vec3 eye, bool animate);
    // after the frame's volumes: the pass
    void build(graph::graph_t& g, const frame::world_targets_t& w, u32 view_hash);
    // the density as the pass leaves it, shares of a full cell at the cells' centres
    graph::image_h density(graph::graph_t& g, u32 slot);
    // per cell and axis what stands between its centre and the lower neighbour's (0: nothing, else how far from there),
    // one texel more than cells along each
    graph::image_h walls(graph::graph_t& g, u32 slot);
    gpu::uint3 cells(u32 slot);
    // after the graph ran: what it did not do is done again
    void commit(const graph::graph_t& g);
    void release(graph::graph_t& g, u32 slot);

    struct stats_t
    {
        u32 volumes = 0;
        u32 steps = 0;
        u64 cells = 0;
        u64 bytes = 0;
    };
    // since begin_frame
    stats_t stats();
} // namespace tau::renderer::fog_sim
