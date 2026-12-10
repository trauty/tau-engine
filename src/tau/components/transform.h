#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

namespace tau
{
    struct shown_pose_t
    {
        vec3 position;
        quat rotation;
    };

    // the locals only, safe to copy; the hierarchy lives in transform_system (parent, first_child, set_parent)
    struct TAU_ENGINE_API transform_t
    {
        static constexpr bool ALWAYS_ENABLED = true;

        vec3 local_position;
        quat local_rotation;
        vec3 local_scale = {1.0f, 1.0f, 1.0f};
    };
} // namespace tau
