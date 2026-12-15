#pragma once

#include "tau/defines.h"

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the move / rotate / scale handles over the selection in the scene view; the primary selection's points as dots
namespace tau::editor::handles
{
    // the toolbar's tools; SELECT shows no handles
    enum class tool_e : u8
    {
        SELECT,
        MOVE,
        ROTATE,
        SCALE,
    };

    // the steps while Ctrl is held during a drag
    struct snaps_t
    {
        f32 move = 0.5f;
        f32 rotate_deg = 15.0f;
        f32 scale = 0.1f;
    };

    // input in update, drawing in a render feature
    void init(editor_context_t& ctx);
    // after the scene view's window
    void update(world_t& world, editor_context_t& ctx);

    tool_e tool();
    // the entity's axes, else the world's; scaling always uses the entity's
    bool local();
    snaps_t& snaps();
    // the snap steps as drag fields (width 0: the window's); true when an edit ended
    bool edit_snaps(f32 width = 0.0f);

    // this frame's: the left button goes to the handles while either is set (a point's dot counts as hovered)
    bool hovered();
    bool dragging();

    // a clicked point (a component field reflected with point()) holds the move handle until dropped; false: none
    // held (or it is being dragged)
    bool drop_point();
} // namespace tau::editor::handles
