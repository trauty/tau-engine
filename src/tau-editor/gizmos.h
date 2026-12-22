#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

namespace tau { struct editor_context_t; }

// the scene view's gizmos: colliders, lights, decals, the volumes' shapes, view links and clip planes, as many as
// the tab's scene_view::gizmo_level_e says. One producer, the main view's. The inspector's
// notes on links and clip planes (what keeps one from working)
namespace tau::editor::gizmos
{
    void init(editor_context_t& ctx);
    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32 view_hash);
} // namespace tau::editor::gizmos
