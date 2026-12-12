#pragma once

#include "tau/components/physics.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/systems/transform.h"

#include <bit>
#include <cstring>
#include <span>
#include <vector>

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

    // its collider_t is turned off itself
    bool collider_off(const ecs::registry_t& reg, ecs::entity_t entity);
    // null collider: the unit box
    shape_t shape_of(const collider_t* collider, bool off, const vec3& scale, body_type_e type);
    shape_t shape_of(const ecs::registry_t& reg, ecs::entity_t entity, const vec3& scale, body_type_e type);
    // the same bits
    bool same_shape(const shape_t& a, const shape_t& b);

    struct pose_t
    {
        vec3 position;
        quat rotation;
    };

    // the same bits: what physics took or built against what is there now
    inline bool same(f32 a, f32 b) { return std::bit_cast<u32>(a) == std::bit_cast<u32>(b); }
    inline bool same(const vec3& a, const vec3& b) { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z); }
    inline bool same(const quat& a, const quat& b)
    { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z) && same(a.w, b.w); }
    inline bool same(const mat4& a, const mat4& b) { return std::memcmp(&a, &b, sizeof(mat4)) == 0; }
    inline bool same(const pose_t& a, const pose_t& b)
    { return same(a.position, b.position) && same(a.rotation, b.rotation); }

    // a collider of a compound body
    struct part_t
    {
        ecs::entity_t entity;
        // its world scale applied, the offset folded into the pose
        shape_t shape;
        // in the body's frame
        pose_t pose;
        u32 layer = 0;
    };

    // a character's shape without colliders: a capsule standing on its origin
    const collider_t& character_capsule();

    // the nearest rigidbody or character at or above the entity, null for none
    ecs::entity_t owner_of(const ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                           ecs::entity_t entity);

    // a body's compound: its own collider (when on), then the colliders below it down to the next owner, in
    // hierarchy order; empty when nothing below has one (the body is its own collider's shape); scale: the owner's
    // world scale, first_child: the owner's
    void parts_of(const ecs::registry_t& reg, ecs::entity_t owner, ecs::entity_t first_child, const vec3& scale,
                  body_type_e type, std::vector<part_t>& out);
    bool same_parts(std::span<const part_t> a, std::span<const part_t> b);
} // namespace tau::physics::detail
