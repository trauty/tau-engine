#pragma once

#include "tau/defines.h"

#include <string>

// the Profiler window: the frame graph (CPU busy / wait, GPU), CPU stages and systems, GPU passes by view and scope,
// memory against the level's target; and the line atop the scene view's Renderer Stats. GPU pass timers run while
// either shows
namespace tau::editor::profiler
{
    enum class gpu_mode_e : u8
    {
        // view > scope > pass
        TREE,
        // passes by cost
        FLAT,
    };

    struct options_t
    {
        bool open = false;
        // the graph's span: 2, 5 or 10 s
        u32 span_s = 5;
        gpu_mode_e gpu_mode = gpu_mode_e::TREE;
        std::string filter;
    };

    // its command
    void init();

    const options_t& options();
    // the saved ones (settings.cpp)
    void set_options(const options_t& options);

    // every frame after the scene view: pulls the completed frames, the window while open
    void draw();

    // "CPU 4.10  GPU 6.80  frame 16.70 ms (60 fps)  VRAM 1.43 GB / 2.00 GB", refreshed 4x a second; empty before
    const std::string& overlay_line();
} // namespace tau::editor::profiler
