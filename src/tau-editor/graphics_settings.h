#pragma once

namespace tau { struct world_t; }

// the live graphics settings (preset and values) and the renderer's debug switches, not saved
namespace tau::editor::graphics_settings
{
    // their commands, Freeze Culling's too
    void init();
    void draw(world_t& world);
} // namespace tau::editor::graphics_settings
