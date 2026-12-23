#pragma once

#include "tau/defines.h"

#include <span>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the Particle Graph window: the open effect as nodes on a canvas, its values changed on them
namespace tau::editor::panels
{
    void init_particle_graph();
    void draw_particle_graph(world_t& world, editor_context_t& ctx);
    // ids of the open effect's; a group's after its nodes
    std::span<const u32> selected_nodes();
    // selected, the view on it
    void show_node(u32 id);
} // namespace tau::editor::panels
