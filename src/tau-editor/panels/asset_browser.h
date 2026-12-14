#pragma once

#include "tau-editor/editor_context.h"
#include "tau/world.h"

#include <string>
#include <vector>

struct ImGuiPayload;

namespace tau::editor::panels
{
    // drag payload: the dragged assets' vfs paths, each null terminated
    constexpr const char* ASSET_PAYLOAD = "TAU_ASSET";
    // empty for another payload or none
    std::vector<std::string> payload_paths(const ImGuiPayload* payload);

    void init_asset_browser(editor_context_t& ctx);
    void draw_asset_browser(world_t& world, editor_context_t& ctx);
    // frame start: the file action the last frame asked for (a stage close must not run mid UI frame)
    void update_asset_browser(world_t& world, editor_context_t& ctx);
} // namespace tau::editor::panels
