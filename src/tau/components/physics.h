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

    // world axes, the bits of rigidbody_t::lock_position / lock_rotation
    enum axis_mask_e : u8
    {
        AXIS_X = 1,
        AXIS_Y = 2,
        AXIS_Z = 4,
    };

    // a change applies to the live body, only static <-> moving rebuilds it
    struct TAU_ENGINE_API rigidbody_t
    {
        body_type_e type = body_type_e::DYNAMIC;
        bool sensor = false;
        bool continuous = false;

        f32 mass = 1.0f;
        f32 friction = 0.5f;
        f32 restitution = 0.0f;
        f32 linear_damping = 0.05f;
        f32 angular_damping = 0.05f;
        f32 gravity_scale = 1.0f;
        // dynamic: axis_mask_e bits it can't move along / turn around
        u8 lock_position = 0;
        u8 lock_rotation = 0;
        bool interpolate = true;
    };

    // moved by the game (physics::move_character), its colliders as a rigidbody's; none: a capsule standing on its
    // origin; up is its local Y
    struct TAU_ENGINE_API character_t
    {
        // walkable up to this slope, in degrees
        f32 max_slope = 45.0f;
        // climbs steps up to this high
        f32 step_height = 0.3f;
        // while it stands, follows the floor down this far (stairs, slopes down)
        f32 floor_snap = 0.3f;
        // pushing bodies and pressing on its ground
        f32 mass = 70.0f;
        // the most force it pushes with
        f32 strength = 100.0f;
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
        // a project layer's slot; a body takes its own collider's, else its first part's
        u32 layer = 0;
    };
} // namespace tau
