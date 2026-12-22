#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/entity.h"
#include "tau/math.h"
#include "tau/physics/layers.h"

#include <optional>
#include <span>
#include <vector>

// bodies exist while playing, created at the next fixed step
// a body: a rigidbody or character with its own collider and the colliders below it down to the next one (a
// compound); a collider with neither at or above it is a static body of its own
// velocities/forces/impulses take the rigidbody's entity and wait for the body
// queries see bodies only (nothing before Play)
namespace tau::physics
{
    enum class contact_phase_e : u8
    {
        BEGIN,
        END,
    };

    struct contact_t
    {
        // the bodies: rigidbody entities, or a collider's own for a collider alone
        entity_ref_t a;
        entity_ref_t b;
        // the colliders that touched first, the END repeats its BEGIN's; a rigidbody without one names its body
        entity_ref_t collider_a;
        entity_ref_t collider_b;
        contact_phase_e phase = contact_phase_e::BEGIN;
        vec3 point;
        vec3 normal;
        // m/s towards each other along the normal as they met, before the collision took it (how loud a hit is); the
        // fastest of the step's touches, 0 for an END
        f32 speed = 0.0f;
    };

    // one BEGIN when two bodies start touching, one END when they stop, however many of their colliders and parts
    // touch; falling asleep ends nothing; in a fixed order
    // fixed update: the previous step's; update: this frame's steps
    // an END for a destroyed body still names it: an entity may be gone when read
    TAU_ENGINE_API std::span<const contact_t> contacts(const world_t& world);

    struct query_filter_t
    {
        u32 layers = ALL_LAYERS;
        bool sensors = false;
        // triangle colliders from behind too; bodies collide with their front faces only (counter-clockwise)
        bool back_faces = false;
        // a body, or any collider of one: the whole body
        entity_ref_t ignore;
    };

    struct hit_t
    {
        entity_ref_t body;
        entity_ref_t collider;
        // a ray's: where it meets the surface; a cast's: the first contact, on the surface
        vec3 point;
        // the surface's, facing the query
        vec3 normal;
        // along the ray / the cast: 0 when it starts inside
        f32 distance = 0.0f;
    };

    enum class query_shape_e : u8
    {
        SPHERE,
        BOX,
        CAPSULE,
    };

    // a shape where a query puts it: centred on position, sized as a collider_t (a box's full size, a capsule's height
    // along its local y, the caps included)
    struct query_shape_t
    {
        query_shape_e shape = query_shape_e::SPHERE;
        vec3 position;
        quat rotation;
        vec3 size = {1.0f, 1.0f, 1.0f};
        f32 radius = 0.5f;
        f32 height = 2.0f;

        static query_shape_t sphere(const vec3& center, f32 radius)
        { return {.shape = query_shape_e::SPHERE, .position = center, .radius = radius}; }
        static query_shape_t box(const vec3& center, const vec3& size, const quat& rotation = {})
        { return {.shape = query_shape_e::BOX, .position = center, .rotation = rotation, .size = size}; }
        static query_shape_t capsule(const vec3& center, f32 radius, f32 height, const quat& rotation = {})
        {
            return {.shape = query_shape_e::CAPSULE,
                    .position = center,
                    .rotation = rotation,
                    .radius = radius,
                    .height = height};
        }
    };

    // each collider once
    struct overlap_t
    {
        entity_ref_t body;
        entity_ref_t collider;
    };

    // the nearest hit, a ray starting inside hits at 0; camera_system::screen_ray makes one from the mouse
    TAU_ENGINE_API std::optional<hit_t> raycast(world_t& world, const ray_t& ray, f32 max_distance,
                                                const query_filter_t& filter = {});
    // the shape swept along direction (any length) up to max_distance: the nearest hit, one starting inside at 0
    TAU_ENGINE_API std::optional<hit_t> cast(world_t& world, const query_shape_t& shape, const vec3& direction,
                                             f32 max_distance, const query_filter_t& filter = {});
    // the queries below refill out, which keeps its capacity across calls
    // nearest hit first
    TAU_ENGINE_API void raycast_all(world_t& world, const ray_t& ray, f32 max_distance, std::vector<hit_t>& out,
                                    const query_filter_t& filter = {});
    // nearest hit first, each collider once
    TAU_ENGINE_API void cast_all(world_t& world, const query_shape_t& shape, const vec3& direction, f32 max_distance,
                                 std::vector<hit_t>& out, const query_filter_t& filter = {});
    TAU_ENGINE_API void overlap(world_t& world, const query_shape_t& shape, std::vector<overlap_t>& out,
                                const query_filter_t& filter = {});

    // characters (character_t): moved by the game, one call per fixed step
    enum class ground_e : u8
    {
        // touching nothing below
        AIR,
        // standing on a slope up to its max_slope
        WALKABLE,
        // on a steeper slope: it slides down
        STEEP,
        // touching something below that doesn't hold it (an edge): it falls
        UNSUPPORTED,
    };

    struct ground_t
    {
        ground_e state = ground_e::AIR;
        // what it stands on or touches below, none in the air
        entity_ref_t body;
        entity_ref_t collider;
        vec3 point;
        // the face it stands on: at an edge the most upward one there, a stair's tread
        vec3 surface_normal;
        // the touch's: leans while the character hangs over an edge, averaged over what holds it
        vec3 contact_normal;
        // the ground's at the point
        vec3 velocity;
    };

    // what a character's move left it touching: walls, its ground, a ceiling
    struct touch_t
    {
        entity_ref_t body;
        entity_ref_t collider;
        vec3 point;
        // the surface's, towards the character
        vec3 normal;
        // the surface's at the point
        vec3 velocity;
    };

    struct character_move_t
    {
        // after collisions: walls take what goes into them, walkable ground the fall, a ceiling the rise; its own,
        // relative to the ground while it stands, to the world in the air (leaving the ground keeps the ground's)
        vec3 velocity;
        ground_t ground;
        // by body, one per collider part or mesh triangle touched (a mesh can touch it more than once: its floor and a
        // wall); valid until the character's next move
        std::span<const touch_t> touches;

        bool grounded() const { return ground.state == ground_e::WALKABLE; }
    };

    // fixed stage only: moves the character over the step by velocity (while it stands its ground's motion is added),
    // slides along what it hits, climbs steps, follows the floor down, pushes dynamic bodies and presses on its
    // ground with the world's gravity; the character's own gravity is the game's (add it to velocity); a write on its
    // transform or above it teleports it; contacts as a body's
    TAU_ENGINE_API character_move_t move_character(entity_ref_t character, const vec3& velocity);
    // the last move's, AIR before its first
    TAU_ENGINE_API ground_t character_ground(entity_ref_t character);

    // 0 without a body
    TAU_ENGINE_API vec3 linear_velocity(entity_ref_t body);
    TAU_ENGINE_API void set_linear_velocity(entity_ref_t body, const vec3& velocity);
    TAU_ENGINE_API vec3 angular_velocity(entity_ref_t body);
    TAU_ENGINE_API void set_angular_velocity(entity_ref_t body, const vec3& velocity);

    enum class force_e : u8
    {
        // newtons (torque: newton metres) over the next step
        FORCE,
        // over the next step, whatever the mass: m/s^2 (torque: rad/s^2)
        ACCELERATION,
        // newton seconds at once
        IMPULSE,
        // m/s (torque: rad/s) at once, whatever the mass
        VELOCITY_CHANGE,
    };

    // dynamic only; the locked axes take none of it
    TAU_ENGINE_API void add_force(entity_ref_t body, const vec3& force, force_e mode = force_e::FORCE);
    TAU_ENGINE_API void add_torque(entity_ref_t body, const vec3& torque, force_e mode = force_e::FORCE);

    // until Stop: each Play starts from the project's layers
    TAU_ENGINE_API void set_layers_collide(world_t& world, u32 a, u32 b, bool collide);
    TAU_ENGINE_API bool layers_collide(const world_t& world, u32 a, u32 b);

    TAU_ENGINE_API void set_gravity(world_t& world, const vec3& gravity);
    TAU_ENGINE_API vec3 gravity(const world_t& world);

    // every collider, or those of the entities (a body's parts below it too)
    TAU_ENGINE_API void draw_colliders(ecs::registry_t& reg, u32 view_hash);
    TAU_ENGINE_API void draw_colliders(ecs::registry_t& reg, u32 view_hash, std::span<const ecs::entity_t> entities);
} // namespace tau::physics
