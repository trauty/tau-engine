#pragma once

// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include "tau/components/physics.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/physics/jolt_job_system_int.h"
#include "tau/physics/physics.h"
#include "tau/physics/shape.h"
#include "tau/systems/transform.h"
#include "tau/world_internal.h"

#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

// the physics state of a world and the helpers its bodies and characters share; engine-private
namespace tau::physics::detail
{
    // object layer: user layer << 1 | moving; broad phase layer: moving or not, static never meets static
    constexpr JPH::BroadPhaseLayer BP_STATIC{0};
    constexpr JPH::BroadPhaseLayer BP_MOVING{1};

    // around what moved, changed shape or went: sleeping bodies resting on it wake
    constexpr f32 WAKE_MARGIN = 0.05f;
    constexpr f32 MIN_MASS = 0.001f;

    inline JPH::Vec3 to_jolt(const vec3& v) { return {v.x, v.y, v.z}; }
    inline JPH::Quat to_jolt(const quat& q) { return JPH::Quat(q.x, q.y, q.z, q.w).Normalized(); }
    inline vec3 from_jolt(JPH::Vec3Arg v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
    inline quat from_jolt(JPH::QuatArg q) { return {q.GetX(), q.GetY(), q.GetZ(), q.GetW()}; }

    inline JPH::ObjectLayer object_layer(u32 layer, bool moving)
    { return static_cast<JPH::ObjectLayer>((std::min(layer, MAX_LAYERS - 1) << 1) | (moving ? 1u : 0u)); }
    inline u32 user_layer(JPH::ObjectLayer layer) { return layer >> 1; }
    inline bool is_moving(JPH::ObjectLayer layer) { return (layer & 1u) != 0; }

    class bp_layers_t final : public JPH::BroadPhaseLayerInterface
    {
      public:
        JPH::uint GetNumBroadPhaseLayers() const override { return 2; }
        JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override
        { return is_moving(layer) ? BP_MOVING : BP_STATIC; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
        const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override
        { return layer == BP_MOVING ? "MOVING" : "STATIC"; }
#endif
    };

    class object_vs_bp_t final : public JPH::ObjectVsBroadPhaseLayerFilter
    {
      public:
        bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer bp) const override
        { return is_moving(layer) || bp == BP_MOVING; }
    };

    class layer_pairs_t final : public JPH::ObjectLayerPairFilter
    {
      public:
        std::array<u32, MAX_LAYERS> collides;

        layer_pairs_t() { collides.fill(ALL_LAYERS); }

        bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override
        {
            if (!is_moving(a) && !is_moving(b)) { return false; }
            return ((collides[user_layer(a)] >> user_layer(b)) & 1u) != 0;
        }
    };

    struct added_t
    {
        JPH::SubShapeIDPair key;
        u64 a;
        u64 b;
        vec3 point;
        vec3 normal;
        f32 speed;
    };

    // per touching sub-shape pair, from Jolt's jobs; read after the update
    class contact_listener_t final : public JPH::ContactListener
    {
      public:
        std::mutex mutex;
        std::vector<added_t> added;
        std::vector<JPH::SubShapeIDPair> removed;

        void OnContactAdded(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& manifold,
                            JPH::ContactSettings&) override
        {
            added_t contact = {
                {a.GetID(), manifold.mSubShapeID1, b.GetID(), manifold.mSubShapeID2},
                a.GetUserData(),
                b.GetUserData(),
                {},
                from_jolt(manifold.mWorldSpaceNormal),
                0.0f
            };
            if (!manifold.mRelativeContactPointsOn1.empty())
            {
                const JPH::RVec3 point = manifold.GetWorldSpaceContactPointOn1(0);
                contact.point = from_jolt(point);
                // the normal points from a to b
                const JPH::Vec3 towards = a.GetPointVelocity(point) - b.GetPointVelocity(point);
                contact.speed = std::max(towards.Dot(manifold.mWorldSpaceNormal), 0.0f);
            }

            std::scoped_lock lock(mutex);
            added.push_back(contact);
        }

        void OnContactRemoved(const JPH::SubShapeIDPair& pair) override
        {
            std::scoped_lock lock(mutex);
            removed.push_back(pair);
        }
    };

    // bodies that woke, from Jolt's jobs and from activating calls
    class activation_listener_t final : public JPH::BodyActivationListener
    {
      public:
        std::mutex mutex;
        std::vector<JPH::BodyID> activated;

        void OnBodyActivated(const JPH::BodyID& id, JPH::uint64) override
        {
            std::scoped_lock lock(mutex);
            activated.push_back(id);
        }

        void OnBodyDeactivated(const JPH::BodyID&, JPH::uint64) override {}
    };

    // a touching sub-shape pair, one of its entity pair's touches
    struct part_touch_t
    {
        u64 pair = 0;
        // Jolt removed it when a body fell asleep: kept until that body was awake for a whole step
        bool asleep = false;
    };

    // touching entities: BEGIN with the first touch, END with the last
    struct pair_t
    {
        ecs::entity_t a = ecs::NULL_ENTITY;
        ecs::entity_t b = ecs::NULL_ENTITY;
        ecs::entity_t collider_a = ecs::NULL_ENTITY;
        ecs::entity_t collider_b = ecs::NULL_ENTITY;
        u32 touches = 0;
        // this step's change: the touches before it, the BEGIN's contact
        u32 before = 0;
        bool changed = false;
        vec3 point;
        vec3 normal;
        f32 speed = 0.0f;
    };

    // a body (and its sub-shape) a character's last move left it touching
    struct character_touch_t
    {
        JPH::BodyID body;
        JPH::SubShapeID sub_shape;
        u64 pair = 0;
    };

    struct state_t
    {
        JPH::TempAllocatorImpl temp_allocator{16 * 1024 * 1024};
        jolt_job_system_integration_t jobs;
        bp_layers_t bp_layers;
        object_vs_bp_t object_vs_bp;
        layer_pairs_t layer_pairs;
        contact_listener_t contact_listener;
        activation_listener_t activation_listener;

        std::unordered_map<JPH::SubShapeIDPair, part_touch_t> touches;
        std::unordered_map<u64, pair_t> pairs;
        // per moving body, its touches kept while it sleeps
        std::unordered_map<JPH::BodyID, std::vector<JPH::SubShapeIDPair>> sleeping;
        // since the last step's contacts
        std::vector<JPH::BodyID> removed;
        // woke during the last update: awake for a whole step after the next
        std::vector<JPH::BodyID> woke;

        std::vector<contact_t> step_contacts;
        std::vector<contact_t> frame_contacts;
        bool in_fixed_step = false;
        // Stop removes every body: no waking
        bool stopping = false;

        bool warned_full = false;
        // a character_t or character_state_t exists: the per-body character checks run
        bool characters = false;
        bool warned_move = false;

        // scratch, kept for its capacity
        std::vector<ecs::entity_t> entities;
        std::vector<ecs::entity_t> implicit;
        std::vector<part_t> parts;
        std::vector<std::pair<u32, ecs::entity_t>> by_depth;
        std::vector<added_t> added;
        std::vector<JPH::SubShapeIDPair> separated;
        std::vector<JPH::BodyID> awake;
        std::vector<u64> changed;
        std::vector<character_touch_t> touching;
        std::vector<u32> touch_order;

        JPH::PhysicsSystem system;
    };

    // the parent a body's locals are taken under and its world matrix; none: the world
    struct parent_frame_t
    {
        ecs::entity_t entity = ecs::NULL_ENTITY;
        mat4 world;
    };

    // simulated side of a rigidbody, a character (its inner body) or a collider alone, not reflected
    struct body_t
    {
        JPH::BodyID id;
        // what it was built from: other settings rebuild it, another shape replaces its shape
        rigidbody_t settings;
        // its own collider's (or the unit box) without parts
        shape_t shape;
        u32 layer = 0;

        // last pose physics took or wrote: world (static, kinematic), local (dynamic: physics writes the locals)
        // transform differs: someone else moved it
        vec3 position;
        quat rotation;
        bool was_active = false;
        // has a shown_pose_t
        bool shown = false;
        // reported once per build and when it comes back
        bool reported_refused = false;
        bool reported_mixed = false;
        bool reported_locks = false;
        bool reported_both = false;

        pose_t previous;
        pose_t current;

        // dynamic: the parent the locals were last taken under; a change above that physics didn't make carries the
        // body along
        parent_frame_t parent;
        // a compound's colliders, its sub-shape user data indexes them
        std::vector<part_t> parts;
    };

    // what a body was given before it exists (applied when it is made, a rebuild's velocities too) and accelerations
    // for the next step; only on bodies that got any, gone once applied
    struct body_input_t
    {
        bool set_linear = false;
        bool set_angular = false;
        vec3 linear_velocity;
        vec3 angular_velocity;
        vec3 force;
        vec3 torque;
        vec3 impulse;
        vec3 angular_impulse;
        vec3 velocity_change;
        vec3 angular_velocity_change;
        vec3 acceleration;
        vec3 angular_acceleration;
    };

    // simulated side of a character beside its body_t (its kinematic inner body: queries, sensors, bodies running
    // into it), not reflected
    struct character_state_t
    {
        JPH::Ref<JPH::CharacterVirtual> character;
        // what it was built from
        character_t settings;
        // the local position it was last placed at and the parent it was under: a change since is a teleport
        vec3 local;
        quat rotation;
        parent_frame_t parent;
        // sorted by body and sub-shape
        std::vector<character_touch_t> touches;
        ground_t ground;
        // teleported since: ground is read again from the refreshed contacts when asked
        bool ground_stale = false;
        // the last move's, its result's span
        std::vector<touch_t> moved;
    };

    inline u64 user_data(ecs::entity_t entity) { return (1ull << 32) | static_cast<u64>(entt::to_integral(entity)); }
    inline ecs::entity_t entity_of(u64 data)
    {
        if ((data >> 32) != 1) { return ecs::NULL_ENTITY; }
        return static_cast<ecs::entity_t>(static_cast<u32>(data));
    }

    // either order
    inline u64 pair_key(ecs::entity_t a, ecs::entity_t b)
    {
        const u64 x = entt::to_integral(a);
        const u64 y = entt::to_integral(b);
        return x < y ? (x << 32) | y : (y << 32) | x;
    }

    inline state_t* state_of(const world_t& world) { return world_access_t::physics_state(world); }

    // entity::teleport's carry since the last step (the game moved the body through a link): the pose a root body's
    // step started from goes along, so what is shown between steps continues (p' = rotation * p + position)
    struct carry_t
    {
        vec3 position;
        quat rotation;
    };
    inline pose_t carried(const carry_t& c, const pose_t& p)
    { return {rotate(c.rotation, p.position) + c.position, normalize(c.rotation * p.rotation)}; }

    inline pose_t local_pose(const transform_t& transform)
    { return {transform.local_position, transform.local_rotation}; }

    parent_frame_t parent_frame(const ecs::registry_t& reg, ecs::entity_t parent);
    // the same parent at the same place
    inline bool same(const parent_frame_t& a, const parent_frame_t& b)
    { return a.entity == b.entity && (a.entity == ecs::NULL_ENTITY || same(a.world, b.world)); }

    pose_t blend(const pose_t& from, const pose_t& to, f32 t);

    // the true world pose and scale, composed from the locals
    struct placement_t
    {
        pose_t pose;
        vec3 scale;
    };

    placement_t placement(const parent_frame_t& parent, const transform_t& transform);
    // parent none: the locals; its world matrix read only when there is one
    placement_t placement_under(const ecs::registry_t& reg, ecs::entity_t parent, const transform_t& transform);
    placement_t placement(const ecs::registry_t& reg, ecs::entity_t entity, const transform_t& transform);

    JPH::AABox bounds(state_t& state, JPH::BodyID id);
    // sleeping bodies in or near the box
    void wake(state_t& state, JPH::AABox box);
    // moved by someone else
    void teleport(state_t& state, JPH::BodyID id, const pose_t& pose, JPH::EActivation activation);

    std::string name_of(const ecs::registry_t& reg, ecs::entity_t entity);
    JPH::RefConst<JPH::Shape> build_body_shape(const shape_t& shape, std::span<const part_t> parts);
    // refused triangles, parts of other layers: once per build and when they come back
    void report_shape(const ecs::registry_t& reg, ecs::entity_t entity, body_t& body, const shape_t& shape,
                      std::span<const part_t> parts, u32 layer);
    // built: the shape built from shape / parts, null builds it; sleeps: false keeps it awake (sensors see it)
    void create_body(state_t& state, ecs::registry_t& reg, ecs::entity_t entity, const rigidbody_t& rb,
                     const transform_t& transform, body_t& body, const placement_t& at, const shape_t& shape,
                     std::span<const part_t> parts, u32 layer, JPH::RefConst<JPH::Shape> built = nullptr,
                     bool sleeps = true);
    void replace_shape(state_t& state, const rigidbody_t& rb, body_t& body, const shape_t& shape,
                       std::span<const part_t> parts, JPH::RefConst<JPH::Shape> built = nullptr);

    // a pair's touches change this step: its BEGIN / END come out with the step's contacts
    void note_change(state_t& state, u64 key, pair_t& pair);
    // the collider of the body's sub-shape: a part's, else the body's own
    ecs::entity_t collider_of(const ecs::registry_t& reg, ecs::entity_t owner, const JPH::Shape& shape,
                              const JPH::SubShapeID& sub_shape);

    // characters (character.cpp)
    // creates its character and inner body or brings them up to its character_t and colliders; true: it has its own
    // collider
    bool refresh_character(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                           ecs::entity_t entity, const character_t& character, const transform_t& transform);
    // before the update: moves made above them or on them since their last move; after it: the step's poses
    void follow_characters(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy);
    void end_characters_step(ecs::registry_t& reg);
    void interpolate_characters(ecs::registry_t& reg, f32 alpha, std::vector<ecs::entity_t>& snapped);
    // touches of bodies that went
    void drop_character_touches(state_t& state, ecs::registry_t& reg, std::span<const JPH::BodyID> removed);
    void on_character_destroyed(ecs::registry_t& reg, ecs::entity_t entity);
} // namespace tau::physics::detail
