#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

namespace tau
{
    struct material_t;
    struct world_t;
} // namespace tau

namespace tau::particles::detail { struct page_t; }
namespace tau::renderer::stats { struct sink_t; }

// the particles on the GPU (particles.slang, particle_sort.slang, particle_light.slang, particle_draw.slang): the
// world's rings (particles_internal.h) move once a frame, a dispatch per class; each view then looks at them (a sprite
// per living one, culled), sorts them far to near, lights and fogs each once and draws them in one draw, over the
// transparent surfaces. Nothing is read back; a world without particles adds no pass
namespace tau::renderer::particles
{
    void init();
    void shutdown();

    // before the frame's first build
    void begin_frame();
    // the material's class is built: particles may be born with it
    bool usable(asset_t<material_t> material);
    // page.blocks of slots; false: out of memory
    bool create_page(tau::particles::detail::page_t& page);
    void destroy_page(tau::particles::detail::page_t& page);

    // the world graph: this frame's births, the others moved on
    void build(graph::graph_t& g, world_t& world);
    // after it ran: what it did not is done again next frame
    void commit(const graph::graph_t& g, world_t& world);

    // over v.scene_color, after transparency::build (fogged: the fog apply ran)
    void draw(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v, world_t& world,
              bool fogged);

    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::particles
