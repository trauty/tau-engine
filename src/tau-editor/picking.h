#pragma once

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// viewport clicks: the instance under the cursor read back from the visibility buffer, resolved to its entity
namespace tau::editor::picking
{
    void init(editor_context_t& ctx);
    // before the commands run: a load or a new world since the click drops it
    void update(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::picking
