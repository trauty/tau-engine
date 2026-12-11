#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    struct collision_mesh_t;

    enum class body_type_e : u8
    {
        STATIC,
        KINEMATIC,
        DYNAMIC
    };

    struct TAU_ENGINE_API rigidbody_t
    {
        body_type_e type = body_type_e::DYNAMIC;
        bool is_sensor = false;
        bool continuous = false;
        u32 layer = 0;

        f32 mass = 1.0f;
        f32 friction = 0.5f;
        f32 restitution = 0.0f;
        f32 linear_damping = 0.05f;
        f32 angular_damping = 0.05f;
        f32 gravity_scale = 1.0f;
        bool interpolate = true;
    };

    enum class collider_shape_e : u8
    {
        BOX,
        SPHERE,
        CAPSULE,
        // a cooked collision mesh: triangles (static, kinematic) or a convex hull
        MESH
    };

    struct TAU_ENGINE_API collider_t
    {
        collider_shape_e shape = collider_shape_e::BOX;
        // box, the full size
        vec3 size = {1.0f, 1.0f, 1.0f};
        // sphere, capsule
        f32 radius = 0.5f;
        // capsule, along local y, the caps included
        f32 height = 2.0f;
        asset_t<collision_mesh_t> mesh;
        vec3 offset = {0.0f, 0.0f, 0.0f};
    };
} // namespace tau
