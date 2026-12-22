#pragma once

#include "tau/defines.h"

#include <imgui/imgui.h>

// ImGui's renderer: the main window inside the frame's graph, platform windows on their own swapchains, textures
namespace tau::editor::imgui
{
    void init();
    void shutdown();
    // after ImGui::Render, once per tick: the textures, then the main window draws it in the frame
    void submit(ImDrawData* draw_data);
    // an image whose colours are premultiplied by its alpha (a canvas), by its sampled id
    constexpr ImTextureID premultiplied(u32 id) { return id | 0x80000000u; }
} // namespace tau::editor::imgui
