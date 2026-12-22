#pragma once

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the UI Document window: the open document's elements as a tree, and the document as the engine draws it, at any size
namespace tau::editor::panels
{
    void init_ui_document();
    void draw_ui_document(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::panels
