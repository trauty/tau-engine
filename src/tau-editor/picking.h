#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// viewport picks read back from the visibility buffer and resolved to an entity: clicks select, a hover pick (asked
// for every frame it is wanted, a few frames behind) names the renderer part under the cursor and where it was hit
namespace tau::editor::picking
{
    void init();
    // before the commands run: a load or a new world since the pick drops it
    void update(world_t& world, editor_context_t& ctx);

    // this frame, pixels of the scene view: a click selects (additive toggles), a hover names the part under it
    void request_click(vec2 pixel, bool additive);
    // hover_t::asked once it is answered
    u64 request_hover(vec2 pixel);
    struct hover_t
    {
        // the request it answers, 0: none yet
        u64 asked = 0;
        bool valid = false;
        ecs::entity_t entity = ecs::NULL_ENTITY;
        // the mesh part of its renderer
        u32 part = 0;
        // the surface's, the normal towards the camera
        vec3 position;
        vec3 normal;
    };
    // the newest answered hover pick
    hover_t hover();
    void clear_hover();
} // namespace tau::editor::picking
