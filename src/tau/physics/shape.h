#pragma once

#include "tau/components/physics.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

namespace JPH { class Shape; }

namespace tau::physics::detail
{
    // below this a shape degenerates (Jolt asserts on 0)
    constexpr f32 MIN_DIMENSION = 0.001f;

    enum class shape_kind_e : u8
    {
        BOX,
        SPHERE,
        CAPSULE,
        TRIANGLES,
        CONVEX,
        // a collider turned off, its collision mesh not loaded yet or refused: collides with nothing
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
        // triangles, convex: the collision mesh's shape (a reload brings another) and the scale it takes
        const JPH::Shape* mesh = nullptr;
        vec3 scale;
        vec3 offset;
        // triangles on a dynamic body: reported when built
        bool refused = false;
    };

    // null collider: the unit box
    shape_t shape_of(const collider_t* collider, bool off, const vec3& scale, body_type_e type);
    shape_t shape_of(const ecs::registry_t& reg, ecs::entity_t entity, const vec3& scale, body_type_e type);
    // the same bits
    bool same_shape(const shape_t& a, const shape_t& b);
} // namespace tau::physics::detail
