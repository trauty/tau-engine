#pragma once

#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <string>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// things put on the surface under the cursor in the scene view. Ctrl+Shift+click stamps a copy of the selection there
// (of one of several), held it paints them; turned and sized at random, with Alt as they are
namespace tau::editor::placing
{
    void init(editor_context_t& ctx);
    // after the scene view's window, before the handles
    void update(world_t& world, editor_context_t& ctx);
    // the left button stamps, now or on the next click
    bool active();

    // a decal lying on the surface, its image upright; on floors its up goes away from the viewer
    quat decal_rotation(vec3 normal, vec3 view_dir);
    // selects it, one undo step
    void place_decal(world_t& world, editor_context_t& ctx, const std::string& material, vec3 at, vec3 normal,
                     vec3 view_dir);
} // namespace tau::editor::placing
