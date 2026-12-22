#pragma once

// what ui::draw submitted, over each view's output (tau/ui/draw_list.h)
namespace tau::renderer::ui_pass
{
    void init();
    void shutdown();
    // at the start of a render, drawn or not: what was submitted since the last one is this frame's
    void begin_frame();
} // namespace tau::renderer::ui_pass
