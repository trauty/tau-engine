#pragma once

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// particle effects in Edit: the selected sources and those below selected entities play, on repeat
namespace tau::editor::particle_edit
{
    void init(editor_context_t& ctx);
    // after the panels, before the world's update
    void update(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::particle_edit
