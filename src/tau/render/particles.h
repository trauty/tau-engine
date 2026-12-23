#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <span>

namespace tau { struct world_t; }

namespace tau::particles::detail { struct page_t; }
namespace tau::renderer::stats { struct sink_t; }

// the particles on the GPU (tau_particle_sim.slang, particle_sort.slang, particle_light.slang,
// tau_particle_draw.slang): the world's rings (particles_internal.h) move once a frame, a dispatch per emitter's graph
// (particles/programs.h); each list of the transparent pass (a view's, its regions': transparency.h) then looks at them
// with its camera (a sprite per living one, culled), sorts them far to near, lights and fogs each once and draws them
// in pieces between its glass surfaces. Nothing is read back; a world without particles adds no pass.
// Large ROUND sprites (smoke) fill the most pixels and hold no detail: in up to TAU_PARTICLE_LAYERS pieces, the
// deepest, they go into a layer of half the resolution each (particle_half.slang), laid over the image before the
// piece's other sprites. Those are dimmed by what of the layer is in front of them, from its density by distance
namespace tau::renderer::particles
{
    void init();
    void shutdown();

    // before the frame's first build
    void begin_frame();
    // page.blocks of slots; false: out of memory
    bool create_page(tau::particles::detail::page_t& page);
    void destroy_page(tau::particles::detail::page_t& page);

    struct update_desc_t
    {
        // the world's main view, null: it has none this frame
        const frame::render_view_t* camera = nullptr;
        // of globals that lead to the world's surfaces
        u32 globals_offset = 0;
        // after their builds
        frame::world_targets_t::tables_t tables;
    };
    // the world graph: this frame's births, the others moved on
    void build(graph::graph_t& g, world_t& world, const update_desc_t& desc);
    // after it ran: what it did not is done again next frame
    void commit(const graph::graph_t& g, world_t& world);

    // a view that shows some
    bool any(const frame::view_targets_t& v);

    // a list as they are drawn with it
    struct list_t
    {
        // its camera's globals
        u32 view_hash = 0;
        // 0: the view's own, else a view region's: skipped without pixels
        u32 region = 0;
        // inside >= 0, at most TAU_PARTICLE_PLANES
        std::span<const vec4> planes;
        // the region's exit, cut there
        vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
        // far to near, at most TAU_PARTICLE_PIECES - 1
        std::span<const gpu::ParticleSurface> surfaces;
        frame::world_targets_t::lights_t lights;
        // the lights through the medium, dense volumes, per-pixel lights; the fog apply ran
        bool full = false;
        bool fogged = false;
    };
    // a list's sprites for the pass that draws them
    struct sprites_t
    {
        pipelines::pipeline_h pipeline;
        const world_t* world = nullptr;
        VkDeviceAddress emitters = 0;
        // the sprites' particles, for steps of Pixel
        VkDeviceAddress groups = 0;
        f32 time = 0.0f;
        graph::buffer_h sprites;
        graph::buffer_h order;
        graph::buffer_h counters;
        vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
        u32 view_hash = 0;
        // without the view's jitter
        bool steady = false;
        // piece k lies behind surface k and in front of those before it; 0: nothing to draw
        u32 pieces = 0;
        // bit k: piece k has a layer
        u32 layered = 0;
        // the view region's, as list_t's
        u32 region = 0;
        graph::image_h layers[TAU_PARTICLE_LAYERS];
        graph::image_h half_depth;
    };
    // looks at them, sorts and lights them; v.covered from then on
    sprites_t add(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v, const list_t& list);
    // draws the layers, against depth as the list's pass has it
    void add_layers(graph::graph_t& g, const frame::view_targets_t& v, sprites_t& s, graph::image_h depth);
    // the pass drawing them, tested against depth and faded at it
    void use(graph::graph_t& g, graph::pass_h pass, const sprites_t& s, graph::image_h depth);
    // recording it: the parameters of its draws, then a piece at a time, its layer first
    VkDeviceAddress upload(const graph::record_ctx_t& rc, const sprites_t& s, graph::image_h depth);
    void draw(const graph::record_ctx_t& rc, const sprites_t& s, VkDeviceAddress params, u32 piece);

    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::particles
