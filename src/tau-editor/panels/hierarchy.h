#pragma once

#include "tau-editor/editor_context.h"
#include "tau/world.h"

namespace tau::editor::panels
{
    // drag payload: entity guid, stands for the selection if part of it
    constexpr const char* ENTITY_PAYLOAD = "TAU_ENTITIES";

    // the Rename command: the hierarchy's inline edit
    void init_hierarchy(editor_context_t& ctx);
    void draw_hierarchy(world_t& world, editor_context_t& ctx);
    // opens the primary's parents and scrolls to it, the next time the hierarchy shows
    void reveal_selection();
} // namespace tau::editor::panels