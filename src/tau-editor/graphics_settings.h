#pragma once

#include "tau/defines.h"

#include <string>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the editor's graphics settings (preset, overrides) and the renderer's debug switches; saved by settings.cpp
namespace tau::editor::graphics_settings
{
    // their commands, Freeze Culling's too
    void init();
    void draw(world_t& world, const editor_context_t& ctx);

    // the debug switches off their defaults, --set ones included; lines: one per switch
    u32 debug_changes(std::string* lines = nullptr);
    void open_debug();
} // namespace tau::editor::graphics_settings
