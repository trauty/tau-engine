#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

namespace tau
{
    // the scene's sky and sun choice; the first one in a scene counts, none: these defaults
    struct TAU_ENGINE_API environment_t
    {
        // multiplies, not normalised
        vec3 sky_color = {0.55f, 0.7f, 1.0f};
        // nits
        f32 sky_intensity = 8000.0f;
        // metres the sun's cascades reach, x the preset's distance scale
        f32 shadow_distance = 150.0f;
        // a sun light; none: the brightest sun
        ecs::entity_t sun = ecs::NULL_ENTITY;
    };
} // namespace tau
