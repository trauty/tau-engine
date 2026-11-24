#pragma once

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// what the viewport outlines this frame: the selection with its children, the highlighted submesh
namespace tau::editor::outline_feed
{
    // after the panels set ctx.slot_highlight
    void submit(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::outline_feed
