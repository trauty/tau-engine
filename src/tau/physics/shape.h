#pragma once

#include "tau/components/physics.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

namespace tau::physics::detail
{
    enum class shape_kind_e : u8
    {
        BOX,
        SPHERE,
        CAPSULE,
        // a collider turned off: collides with nothing
        EMPTY
    };

    // a collider in its body's frame with the world scale applied: what the body is built from, compared for a
    // rebuild and drawn
    struct shape_t
    {
        shape_kind_e kind = shape_kind_e::EMPTY;
        // box
        vec3 half_extents;
        // sphere, capsule
        f32 radius = 0.0f;
        // capsule: half the cylinder between the caps, never 0 (that is a sphere)
        f32 half_height = 0.0f;
        vec3 offset;
    };

    // null collider: the unit box
    shape_t shape_of(const collider_t* collider, bool off, const vec3& scale);
    shape_t shape_of(const ecs::registry_t& reg, ecs::entity_t entity, const vec3& scale);
    // the same bits
    bool same_shape(const shape_t& a, const shape_t& b);
} // namespace tau::physics::detail
