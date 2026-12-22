#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/ui/document.h"

#include <span>

namespace tau::ui::detail
{
    // an element as the layout sees it; all lengths in output pixels
    struct layout_item_t
    {
        // in pre-order: its first child follows it, the next sibling is at the end of what is below it
        u32 end = 0;
        // takes no room, nor does what is below it
        bool hidden = false;
        // its own content's height comes from its width
        bool wraps = false;
        // its children keep their sizes along the stack
        bool scrolls = false;
        stack_e stack = stack_e::COLUMN;
        justify_e justify = justify_e::START;
        align_e align = align_e::START;
        f32 gap = 0.0f;
        length_t size[2];
        // left, top; right, bottom
        vec2 pad_low;
        vec2 pad_high;
        vec2 least;
        // 0: any
        vec2 most;
        vec2 anchor;
        vec2 offset;
        // its text's in one piece, its image's
        vec2 content;

        // out, not on whole pixels
        vec2 at;
        vec2 extent;
        // as large as its content asks for
        vec2 fit;
        // of its children along the stack, with their gaps
        f32 length = 0.0f;
    };

    // the content's height at a width
    using height_fn = f32 (*)(void* user, u32 item, f32 width);

    // the root and what is below it, in a room at 0, 0
    void layout(std::span<layout_item_t> items, u32 root, vec2 extent, height_fn height, void* user);
} // namespace tau::ui::detail
