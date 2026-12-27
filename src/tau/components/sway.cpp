#include "tau/components/sway.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_sway(types_t& types)
    {
        component<sway_t>(
            types, icon("sway"),
            tooltip("The meshes of this entity and of everything under it bend in the wind of the scene's "
                    "force fields, from the entity's origin to their top (or down, where they hang)"))
            .field<&sway_t::bend>(units::DEGREES, range(0.0, 60.0),
                                  tooltip("How far its tip turns over in a wind of 5 m/s"))
            .field<&sway_t::frequency>(min(0.0), units::HERTZ,
                                       tooltip("Swings a second. 0: by its height, tall ones slower"))
            .field<&sway_t::flutter>(min(0.0), units::METRES, tooltip("How far its leaves tremble in a wind of 5 m/s"));
    }
} // namespace tau::reflection
