#pragma once

#include "imgui.h"
#include "tau/defines.h"

// tau's logo: src/tau-editor/resources/logo/tau.png (exported from tau.svg by export.sh beside it), resampled to the
// exact pixel size of each place that draws it; the window's icon too (a Windows exe has it as a resource instead)
namespace tau::editor::logo
{
    // after ImGui's context; a missing file leaves the logo out with a warning
    void init();
    // before the frame: sizes no longer drawn go (a UI scale change leaves its old ones)
    void update();
    // after the ImGui backend's shutdown, before ImGui's context goes
    void shutdown();

    // the logo in a square of side size, its top-left corner at min (both on whole pixels)
    void draw(ImDrawList* draw, ImVec2 min, f32 size);
    // as an item at the cursor
    void image(f32 size);
} // namespace tau::editor::logo
