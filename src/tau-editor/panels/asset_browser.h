#pragma once

#include "tau-editor/editor_context.h"
#include "tau/world.h"

namespace tau::editor::panels
{
    // drag payload: asset vfs path, null terminated
    constexpr const char* ASSET_PAYLOAD = "TAU_ASSET";

    void init_asset_browser(editor_context_t& ctx);
    void draw_asset_browser(world_t& world, editor_context_t& ctx);
    // frame start: the file action the last frame asked for (a stage close must not run mid UI frame)
    void update_asset_browser(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::panels
