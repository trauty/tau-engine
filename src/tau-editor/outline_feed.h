#pragma once

#include "tau/defines.h"

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// what the viewport outlines this frame: the selection with its children, the highlighted submesh
namespace tau::editor::outline_feed
{
    // this frame's highlighted submesh (an inspector slot hovered, a material dragged over it); all: every slot of the
    // renderer
    void highlight(u64 guid, u32 submesh, bool all);
    // after the panels
    void submit(world_t& world, const editor_context_t& ctx);
} // namespace tau::editor::outline_feed
