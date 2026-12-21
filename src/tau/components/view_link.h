#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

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

    // a world matrix's rotation and position (scales and shear dropped): a link's frame
    TAU_ENGINE_API mat4 view_link_frame(const mat4& world);
    // a point seen through the surface's front to where it lies on the far side (the surface's and the exit's world
    // matrices)
    TAU_ENGINE_API mat4 view_link_through(const mat4& surface, const mat4& exit);
} // namespace tau
