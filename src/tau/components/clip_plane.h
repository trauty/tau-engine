#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

namespace tau
{
    // the mesh renderers of the entity and of everything under it keep only what lies in front of the plane entity's
    // frame (its local +Z side of its z = 0 plane, as a view link's surface); one further down keeps its own. Drawn
    // views and shadow maps clip; rays (GI, reflections, ray shadows) see the whole mesh. A halfway object at a view
    // link (clipped at the surface) and its copy at the exit (clipped at the exit), a cutaway
    struct TAU_ENGINE_API clip_plane_t
    {
        ecs::entity_t plane = ecs::NULL_ENTITY;
        bool enabled = true;
    };
} // namespace tau
