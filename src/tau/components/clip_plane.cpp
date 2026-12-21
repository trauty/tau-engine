#include "tau/components/clip_plane.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_clip_plane(types_t& types)
    {
        component<clip_plane_t>(
            types, icon("clip_plane"),
            tooltip("The meshes of this entity and of everything under it keep only what lies in front of the plane "
                    "entity (its +Z side of its z = 0 plane). Rays still see the whole mesh"))
            .field<&clip_plane_t::plane>(tooltip("The frame whose z = 0 plane cuts, its +Z side kept"))
            .field<&clip_plane_t::enabled>();
    }
} // namespace tau::reflection
