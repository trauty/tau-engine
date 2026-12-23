#pragma once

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
} // namespace tau::editor::panels
