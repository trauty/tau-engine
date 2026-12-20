#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

namespace tau
{
    // the entity's mesh shows the world as seen from another frame: what lies beyond its front (its local +Z side;
    // the mesh drawn in its z = 0 plane) continues out of the exit's front, turned half a turn about +Y (a pair: each
    // the other's exit). Rigid: scales are ignored. Off, past graphics.view_links.max_depth or beyond the region budget
    // the mesh shows its own material; rays (shadows, GI, reflections) always see the mesh
    struct TAU_ENGINE_API view_link_t
    {
        ecs::entity_t exit = ecs::NULL_ENTITY;
        bool enabled = true;
    };
} // namespace tau
