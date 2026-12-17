#pragma once

namespace tau::editor::panels
{
    void draw_console();

    // the console's lines alone, filling the space left, for the wait screen before the panel exists
    void draw_log_view();
    // the panel in front with its errors shown (a failed build)
    void show_errors();
} // namespace tau::editor::panels