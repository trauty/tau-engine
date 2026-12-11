#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/entity.h"
#include "tau/math.h"

#include <optional>
#include <span>
#include <vector>

// bodies exist while playing, created at the next fixed step
// velocities/forces/impulses wait for the body
// queries see bodies only (nothing before Play)
namespace tau::physics
{
    constexpr u32 MAX_LAYERS = 32;
    constexpr u32 ALL_LAYERS = 0xffffffffu;

    enum class contact_phase_e : u8
    {
        BEGIN,
        END,
    };

    struct contact_t
    {
        entity_ref_t a;
        entity_ref_t b;
        contact_phase_e phase = contact_phase_e::BEGIN;
        vec3 point;
        vec3 normal;
    };

    // one BEGIN when two entities start touching, one END when they stop, however many of their parts touch; falling
    // asleep ends nothing; in a fixed order
    // fixed update: the previous step's; update: this frame's steps
    // an END for a destroyed body still names it: an entity may be gone when read
    TAU_ENGINE_API std::span<const contact_t> contacts(const world_t& world);

    struct query_filter_t
    {
        u32 layers = ALL_LAYERS;
        bool sensors = false;
        // triangle colliders from behind too; bodies collide with their front faces only (counter-clockwise)
        bool back_faces = false;
        entity_ref_t ignore;
    };

    struct ray_hit_t
    {
        entity_ref_t entity;
        vec3 point;
        vec3 normal;
        f32 distance = 0.0f;
    };

    // the nearest hit, a ray starting inside hits at 0; camera_system::screen_ray makes one from the mouse
    TAU_ENGINE_API std::optional<ray_hit_t> raycast(world_t& world, const ray_t& ray, f32 max_distance,
                                                    const query_filter_t& filter = {});
    // the queries below refill out, which keeps its capacity across calls; raycast_all nearest hit first
    TAU_ENGINE_API void raycast_all(world_t& world, const ray_t& ray, f32 max_distance, std::vector<ray_hit_t>& out,
                                    const query_filter_t& filter = {});
    TAU_ENGINE_API void overlap_sphere(world_t& world, const vec3& center, f32 radius, std::vector<entity_ref_t>& out,
                                       const query_filter_t& filter = {});
    TAU_ENGINE_API void overlap_box(world_t& world, const vec3& center, const vec3& half_extents, const quat& rotation,
                                    std::vector<entity_ref_t>& out, const query_filter_t& filter = {});

    // 0 without a body
    TAU_ENGINE_API vec3 linear_velocity(entity_ref_t body);
    TAU_ENGINE_API void set_linear_velocity(entity_ref_t body, const vec3& velocity);
    TAU_ENGINE_API vec3 angular_velocity(entity_ref_t body);
    TAU_ENGINE_API void set_angular_velocity(entity_ref_t body, const vec3& velocity);

    // dynamic only; forces over the next step, impulses at once
    TAU_ENGINE_API void add_force(entity_ref_t body, const vec3& force);
    TAU_ENGINE_API void add_torque(entity_ref_t body, const vec3& torque);
    TAU_ENGINE_API void add_impulse(entity_ref_t body, const vec3& impulse);
    TAU_ENGINE_API void add_angular_impulse(entity_ref_t body, const vec3& impulse);

    TAU_ENGINE_API void set_layers_collide(world_t& world, u32 a, u32 b, bool collide);
    TAU_ENGINE_API bool layers_collide(const world_t& world, u32 a, u32 b);

    TAU_ENGINE_API void set_gravity(world_t& world, const vec3& gravity);
    TAU_ENGINE_API vec3 gravity(const world_t& world);

    TAU_ENGINE_API void draw_colliders(ecs::registry_t& reg, u32 view_hash);
} // namespace tau::physics
