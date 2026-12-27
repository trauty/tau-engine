#pragma once

#include "tau/defines.h"

namespace tau
{
    // a plant, a banner, a hanging lamp: the mesh renderers of the entity and of everything under it bend in the
    // world's air (force_field_t) like a stem that starts at the entity's origin and goes to the meshes' top, or down
    // to their lowest point where they hang from it; one further down bends its own. Solid fields press
    // them aside. Physics sees them at rest, so do reflections and GI on devices without ray queries. Skinned meshes
    // do not sway
    struct TAU_ENGINE_API sway_t
    {
        // degrees its tip turns over in a wind of 5 m/s; more in a stronger one, less and less so
        f32 bend = 15.0f;
        // swings a second, 0: by its height (a flower twice, a tree every three seconds)
        f32 frequency = 0.0f;
        // metres its leaves tremble in a wind of 5 m/s
        f32 flutter = 0.01f;
    };
} // namespace tau
