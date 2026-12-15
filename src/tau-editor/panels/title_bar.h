#pragma once

#include "tau-editor/editor_context.h"
#include "tau/world.h"

// the main menu bar; with window::custom_title_bar the window's title bar: the title and the window buttons too
namespace tau::editor::panels
{
    // the window commands, before the settings load their keys
    void init_title_bar();
    // menus with a project open; also the OS title
    void draw_title_bar(world_t& world, editor_context_t& ctx);
    // after ImGui::Render: the bar's free space and what covers it, for the window's hit test
    void publish_title_bar();
} // namespace tau::editor::panels
