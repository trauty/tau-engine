#include "tau/physics/physics.h"

// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include "tau/components/physics.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/log.h"
#include "tau/physics/jolt_job_system_int.h"
#include "tau/physics/physics_internal.h"
#include "tau/physics/shape.h"
#include "tau/render/overlay.h"
#include "tau/systems/transform.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/IssueReporting.h>
#include <Jolt/Core/Memory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace tau::physics::detail
{
    // object layer: user layer << 1 | moving; broad phase layer: moving or not, static never meets static
    constexpr JPH::BroadPhaseLayer BP_STATIC{0};
    constexpr JPH::BroadPhaseLayer BP_MOVING{1};

    // around what moved, changed shape or went: sleeping bodies resting on it wake
    constexpr f32 WAKE_MARGIN = 0.05f;
    constexpr f32 MIN_MASS = 0.001f;

    JPH::ObjectLayer object_layer(u32 layer, bool moving)
    { return static_cast<JPH::ObjectLayer>((std::min(layer, MAX_LAYERS - 1) << 1) | (moving ? 1u : 0u)); }
    u32 user_layer(JPH::ObjectLayer layer) { return layer >> 1; }
    bool is_moving(JPH::ObjectLayer layer) { return (layer & 1u) != 0; }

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
                {}
            };
            const JPH::Vec3 normal = manifold.mWorldSpaceNormal;
            contact.normal = {normal.GetX(), normal.GetY(), normal.GetZ()};
            if (!manifold.mRelativeContactPointsOn1.empty())
            {
                const JPH::RVec3 point = manifold.GetWorldSpaceContactPointOn1(0);
                contact.point = {static_cast<f32>(point.GetX()), static_cast<f32>(point.GetY()),
                                 static_cast<f32>(point.GetZ())};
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
    struct touch_t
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
        u32 touches = 0;
        // this step's change: the touches before it, the BEGIN's contact
        u32 before = 0;
        bool changed = false;
        vec3 point;
        vec3 normal;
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

        std::unordered_map<JPH::SubShapeIDPair, touch_t> touches;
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

        // scratch, kept for its capacity
        std::vector<ecs::entity_t> entities;
        std::vector<added_t> added;
        std::vector<JPH::SubShapeIDPair> separated;
        std::vector<JPH::BodyID> awake;
        std::vector<u64> changed;

        JPH::PhysicsSystem system;
    };

    struct pose_t
    {
        vec3 position;
        quat rotation;
    };

    // simulated side of a rigidbody, not reflected
    struct body_t
    {
        JPH::BodyID id;
        // what it was built from: other settings rebuild it, another shape replaces its shape
        rigidbody_t settings;
        shape_t shape;

        // last pose physics took or wrote: world (static, kinematic), local (dynamic: physics writes the locals)
        // transform differs: someone else moved it
        vec3 position;
        quat rotation;
        bool was_active = false;
        // has a shown_pose_t
        bool shown = false;

        pose_t previous;
        pose_t current;

        bool set_linear = false;
        bool set_angular = false;
        vec3 linear_velocity;
        vec3 angular_velocity;
        vec3 force;
        vec3 torque;
        vec3 impulse;
        vec3 angular_impulse;
    };

    namespace
    {
        std::mutex g_jolt_mutex;
        u32 g_jolt_users = 0;

        void trace(const char* format, ...)
        {
            va_list args;
            va_start(args, format);
            char buffer[1024];
            vsnprintf(buffer, sizeof(buffer), format, args);
            va_end(args);
            TAU_LOG_WARN("PHYSICS", "{}", buffer);
        }
    } // namespace

    // from load jobs too
    void acquire_jolt()
    {
        std::scoped_lock lock(g_jolt_mutex);
        if (g_jolt_users++ > 0) { return; }

        JPH::RegisterDefaultAllocator();
        JPH::Trace = &trace;
        JPH::Factory::sInstance = new JPH::Factory;
        JPH::RegisterTypes();
    }

    void release_jolt()
    {
        std::scoped_lock lock(g_jolt_mutex);
        if (--g_jolt_users > 0) { return; }

        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }

    namespace
    {
        JPH::Vec3 to_jolt(const vec3& v) { return {v.x, v.y, v.z}; }
        JPH::Quat to_jolt(const quat& q) { return JPH::Quat(q.x, q.y, q.z, q.w).Normalized(); }
        vec3 from_jolt(JPH::Vec3Arg v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
        quat from_jolt(JPH::QuatArg q) { return {q.GetX(), q.GetY(), q.GetZ(), q.GetW()}; }

        u64 user_data(ecs::entity_t entity) { return (1ull << 32) | static_cast<u64>(entt::to_integral(entity)); }
        ecs::entity_t entity_of(u64 data)
        {
            if ((data >> 32) != 1) { return ecs::NULL_ENTITY; }
            return static_cast<ecs::entity_t>(static_cast<u32>(data));
        }

        // either order
        u64 pair_key(ecs::entity_t a, ecs::entity_t b)
        {
            const u64 x = entt::to_integral(a);
            const u64 y = entt::to_integral(b);
            return x < y ? (x << 32) | y : (y << 32) | x;
        }

        state_t* state_of(const world_t& world) { return world_access_t::physics_state(world); }

        JPH::EMotionType motion_type(body_type_e type)
        {
            switch (type)
            {
            case body_type_e::STATIC: return JPH::EMotionType::Static;
            case body_type_e::KINEMATIC: return JPH::EMotionType::Kinematic;
            case body_type_e::DYNAMIC: break;
            }
            return JPH::EMotionType::Dynamic;
        }

        bool same(f32 a, f32 b) { return std::bit_cast<u32>(a) == std::bit_cast<u32>(b); }

        // all but interpolate, which the body doesn't hold
        bool same_settings(const rigidbody_t& a, const rigidbody_t& b)
        {
            return a.type == b.type && a.is_sensor == b.is_sensor && a.continuous == b.continuous &&
                   a.layer == b.layer && same(a.mass, b.mass) && same(a.friction, b.friction) &&
                   same(a.restitution, b.restitution) && same(a.linear_damping, b.linear_damping) &&
                   same(a.angular_damping, b.angular_damping) && same(a.gravity_scale, b.gravity_scale);
        }

        // the true world pose and scale, composed from the locals
        struct placement_t
        {
            pose_t pose;
            vec3 scale;
        };

        placement_t placement(ecs::registry_t& reg, ecs::entity_t entity, const transform_t& transform)
        {
            const ecs::entity_t parent = transform_system::parent(reg, entity);
            if (parent == ecs::NULL_ENTITY)
            {
                return {
                    {transform.local_position, transform.local_rotation},
                    transform.local_scale
                };
            }

            const mat4 parent_world = transform_system::world_matrix(reg, parent);
            return {
                {transform_point(parent_world, transform.local_position),
                 rotation_of(parent_world) * transform.local_rotation},
                scale_of(parent_world) * transform.local_scale
            };
        }

        void set_local_pose(ecs::registry_t& reg, ecs::entity_t entity, transform_t& transform, const pose_t& world)
        {
            const ecs::entity_t parent = transform_system::parent(reg, entity);
            if (parent == ecs::NULL_ENTITY)
            {
                transform.local_position = world.position;
                transform.local_rotation = world.rotation;
                return;
            }

            const mat4 parent_world = transform_system::world_matrix(reg, parent);
            transform.local_position = transform_point(inverse(parent_world), world.position);
            transform.local_rotation = normalize(inverse(rotation_of(parent_world)) * world.rotation);
        }

        pose_t local_pose(const transform_t& transform) { return {transform.local_position, transform.local_rotation}; }

        bool same_pose(const pose_t& a, const pose_t& b)
        {
            return std::memcmp(&a.position, &b.position, sizeof(vec3)) == 0 &&
                   std::memcmp(&a.rotation, &b.rotation, sizeof(quat)) == 0;
        }

        pose_t blend(const pose_t& from, const pose_t& to, f32 t)
        {
            const quat& q0 = from.rotation;
            const quat& q1 = to.rotation;

            const f32 sign = q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w < 0.0f ? -1.0f : 1.0f;
            const f32 u = 1.0f - t;
            const f32 v = t * sign;
            const quat rotation = {q0.x * u + q1.x * v, q0.y * u + q1.y * v, q0.z * u + q1.z * v, q0.w * u + q1.w * v};
            return {from.position + (to.position - from.position) * t, normalize(rotation)};
        }

        // Jolt rounds a box's corners by it: at most its smallest half extent
        f32 convex_radius(const vec3& half)
        { return std::min(JPH::cDefaultConvexRadius, std::min(std::min(half.x, half.y), half.z)); }

        JPH::RefConst<JPH::Shape> build_shape(const shape_t& shape)
        {
            JPH::RefConst<JPH::Shape> built;
            switch (shape.kind)
            {
            case shape_kind_e::EMPTY: return new JPH::EmptyShape();
            case shape_kind_e::SPHERE: built = new JPH::SphereShape(shape.radius); break;
            case shape_kind_e::CAPSULE: built = new JPH::CapsuleShape(shape.half_height, shape.radius); break;
            case shape_kind_e::TRIANGLES:
            case shape_kind_e::CONVEX:
            {
                const vec3& s = shape.scale;
                built = shape.mesh;
                if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f) { built = new JPH::ScaledShape(built, to_jolt(s)); }
                break;
            }
            case shape_kind_e::BOX:
                built = new JPH::BoxShape(to_jolt(shape.half_extents), convex_radius(shape.half_extents));
                break;
            }

            const vec3& offset = shape.offset;
            if (offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f)
            {
                built = new JPH::RotatedTranslatedShape(to_jolt(offset), JPH::Quat::sIdentity(), built);
            }
            return built;
        }

        JPH::AABox bounds(state_t& state, JPH::BodyID id)
        { return state.system.GetBodyInterfaceNoLock().GetTransformedShape(id).GetWorldSpaceBounds(); }

        void wake(state_t& state, JPH::AABox box)
        {
            box.ExpandBy(JPH::Vec3::sReplicate(WAKE_MARGIN));
            state.system.GetBodyInterfaceNoLock().ActivateBodiesInAABox(box, {}, {});
        }

        // moved by someone else
        void teleport(state_t& state, JPH::BodyID id, const pose_t& pose, JPH::EActivation activation)
        {
            JPH::AABox box = bounds(state, id);
            state.system.GetBodyInterfaceNoLock().SetPositionAndRotation(id, to_jolt(pose.position),
                                                                         to_jolt(pose.rotation), activation);
            box.Encapsulate(bounds(state, id));
            wake(state, box);
        }

        // its touches kept from a sleep end with the next step's contacts
        void remove_body(state_t& state, JPH::BodyID id)
        {
            const JPH::AABox box = bounds(state, id);
            JPH::BodyInterface& bodies = state.system.GetBodyInterface();
            bodies.RemoveBody(id);
            bodies.DestroyBody(id);
            if (state.stopping) { return; }
            wake(state, box);
            state.removed.push_back(id);
        }

        void on_body_destroyed(ecs::registry_t& reg, ecs::entity_t entity)
        {
            body_t& body = reg.get<body_t>(entity);
            state_t* const* state = reg.ctx().find<state_t*>();
            if (body.id.IsInvalid() || !state || !*state) { return; }

            remove_body(**state, body.id);
            body.id = JPH::BodyID();
        }

        void report_refused(const ecs::registry_t& reg, ecs::entity_t entity, const shape_t& shape)
        {
            if (!shape.refused) { return; }
            const tag_t* tag = reg.try_get<tag_t>(entity);
            TAU_LOG_ERROR("PHYSICS",
                          "'{}' (entity {}): a dynamic body can't collide as triangles, it collides as nothing: import "
                          "its model with Collision Convex",
                          tag ? tag->name : std::string{}, entt::to_integral(entity));
        }

        void create_body(state_t& state, ecs::registry_t& reg, ecs::entity_t entity, const rigidbody_t& rb,
                         const transform_t& transform, body_t& body, const placement_t& at)
        {
            JPH::BodyInterface& bodies = state.system.GetBodyInterface();
            const bool moving = rb.type != body_type_e::STATIC;
            const shape_t shape = shape_of(reg, entity, at.scale, rb.type);
            report_refused(reg, entity, shape);

            const JPH::RefConst<JPH::Shape> built = build_shape(shape);
            JPH::BodyCreationSettings settings(built, to_jolt(at.pose.position), to_jolt(at.pose.rotation),
                                               motion_type(rb.type), object_layer(rb.layer, moving));
            settings.mIsSensor = rb.is_sensor;
            settings.mCollideKinematicVsNonDynamic = rb.is_sensor && rb.type == body_type_e::KINEMATIC;
            settings.mMotionQuality = rb.continuous ? JPH::EMotionQuality::LinearCast : JPH::EMotionQuality::Discrete;
            settings.mFriction = rb.friction;
            settings.mRestitution = rb.restitution;
            settings.mLinearDamping = rb.linear_damping;
            settings.mAngularDamping = rb.angular_damping;
            settings.mGravityFactor = rb.gravity_scale;
            settings.mUserData = user_data(entity);
            if (rb.type == body_type_e::DYNAMIC)
            {
                settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
                settings.mMassPropertiesOverride.mMass = std::max(rb.mass, MIN_MASS);
            }
            else if (rb.type == body_type_e::KINEMATIC && shape.kind == shape_kind_e::TRIANGLES)
            {
                // triangles have no volume: the box around them
                const JPH::Vec3 size =
                    JPH::Vec3::sMax(built->GetLocalBounds().GetSize(), JPH::Vec3::sReplicate(MIN_DIMENSION));
                settings.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
                settings.mMassPropertiesOverride.SetMassAndInertiaOfSolidBox(size, 1.0f);
                settings.mMassPropertiesOverride.ScaleToMass(std::max(rb.mass, MIN_MASS));
            }

            body.id =
                bodies.CreateAndAddBody(settings, moving ? JPH::EActivation::Activate : JPH::EActivation::DontActivate);
            if (body.id.IsInvalid())
            {
                if (!state.warned_full)
                {
                    TAU_LOG_ERROR("PHYSICS", "Out of bodies, {} exist", state.system.GetNumBodies());
                    state.warned_full = true;
                }
                return;
            }

            const bool dynamic = rb.type == body_type_e::DYNAMIC;
            body.settings = rb;
            body.shape = shape;
            body.position = dynamic ? transform.local_position : at.pose.position;
            body.rotation = dynamic ? transform.local_rotation : at.pose.rotation;
            body.was_active = moving;
            body.previous = body.current = local_pose(transform);

            if (dynamic)
            {
                if (body.set_linear) { bodies.SetLinearVelocity(body.id, to_jolt(body.linear_velocity)); }
                if (body.set_angular) { bodies.SetAngularVelocity(body.id, to_jolt(body.angular_velocity)); }
                bodies.AddForceAndTorque(body.id, to_jolt(body.force), to_jolt(body.torque));
                bodies.AddImpulse(body.id, to_jolt(body.impulse));
                bodies.AddAngularImpulse(body.id, to_jolt(body.angular_impulse));
            }
            body.set_linear = body.set_angular = false;
            body.force = body.torque = body.impulse = body.angular_impulse = {};
        }

        void replace_shape(state_t& state, const rigidbody_t& rb, body_t& body, const shape_t& shape)
        {
            JPH::AABox box = bounds(state, body.id);
            // triangles have no mass of their own: a kinematic body keeps its last
            state.system.GetBodyInterface().SetShape(body.id, build_shape(shape), shape.kind != shape_kind_e::TRIANGLES,
                                                     rb.type == body_type_e::STATIC ? JPH::EActivation::DontActivate
                                                                                    : JPH::EActivation::Activate);
            body.shape = shape;
            box.Encapsulate(bounds(state, body.id));
            wake(state, box);

            // the new shape's own mass came with it: the rigidbody's again, its inertia scaled along
            if (rb.type == body_type_e::DYNAMIC)
            {
                const JPH::BodyLockWrite lock(state.system.GetBodyLockInterface(), body.id);
                if (lock.Succeeded())
                {
                    lock.GetBody().GetMotionProperties()->ScaleToMass(std::max(rb.mass, MIN_MASS));
                }
            }
        }

        void note_change(state_t& state, u64 key, pair_t& pair)
        {
            if (pair.changed) { return; }
            pair.changed = true;
            pair.before = pair.touches;
            state.changed.push_back(key);
        }

        void drop_touch(state_t& state, std::unordered_map<JPH::SubShapeIDPair, touch_t>::iterator touch)
        {
            const u64 key = touch->second.pair;
            pair_t& pair = state.pairs[key];
            note_change(state, key, pair);
            pair.touches--;
            state.touches.erase(touch);
        }

        // awake for a whole step or gone: its touches kept from a sleep that the step didn't bring back ended
        void settle_sleeping(state_t& state, JPH::BodyID id)
        {
            const auto it = state.sleeping.find(id);
            if (it == state.sleeping.end()) { return; }

            for (const JPH::SubShapeIDPair& key : it->second)
            {
                const auto touch = state.touches.find(key);
                if (touch != state.touches.end() && touch->second.asleep) { drop_touch(state, touch); }
            }
            state.sleeping.erase(it);
        }

        bool asleep(const JPH::BodyInterface& bodies, JPH::BodyID id)
        { return !bodies.IsActive(id) && bodies.GetMotionType(id) != JPH::EMotionType::Static; }

        bool by_key(const JPH::SubShapeIDPair& a, const JPH::SubShapeIDPair& b)
        { return std::memcmp(&a, &b, sizeof(JPH::SubShapeIDPair)) < 0; }

        // Jolt's per sub-shape adds and removes into per entity pair BEGIN / END
        void update_contacts(world_t& world, state_t& state)
        {
            const JPH::BodyInterface& bodies = state.system.GetBodyInterfaceNoLock();
            {
                std::scoped_lock lock(state.contact_listener.mutex);
                state.added.swap(state.contact_listener.added);
                state.separated.swap(state.contact_listener.removed);
            }
            // from Jolt's jobs in any order
            std::sort(state.added.begin(), state.added.end(),
                      [](const added_t& a, const added_t& b) { return by_key(a.key, b.key); });
            std::sort(state.separated.begin(), state.separated.end(), by_key);

            for (const JPH::SubShapeIDPair& key : state.separated)
            {
                const auto touch = state.touches.find(key);
                if (touch == state.touches.end()) { continue; }

                // a body fell asleep: Jolt drops its contacts, the touch stays
                const JPH::BodyID one = key.GetBody1ID();
                const JPH::BodyID two = key.GetBody2ID();
                const bool both = bodies.IsAdded(one) && bodies.IsAdded(two);
                const bool one_asleep = both && asleep(bodies, one);
                const bool two_asleep = both && asleep(bodies, two);
                if (one_asleep || two_asleep)
                {
                    touch->second.asleep = true;
                    if (one_asleep) { state.sleeping[one].push_back(key); }
                    if (two_asleep) { state.sleeping[two].push_back(key); }
                    continue;
                }
                drop_touch(state, touch);
            }
            state.separated.clear();

            for (const JPH::BodyID id : state.removed) { settle_sleeping(state, id); }
            state.removed.clear();

            for (const added_t& add : state.added)
            {
                const auto [touch, inserted] = state.touches.try_emplace(add.key);
                if (!inserted)
                {
                    touch->second.asleep = false;
                    continue;
                }

                const ecs::entity_t a = entity_of(add.a);
                const ecs::entity_t b = entity_of(add.b);
                const u64 key = pair_key(a, b);
                touch->second.pair = key;
                pair_t& pair = state.pairs[key];
                note_change(state, key, pair);
                if (pair.touches++ == 0)
                {
                    pair.a = a;
                    pair.b = b;
                    pair.point = add.point;
                    pair.normal = add.normal;
                }
            }
            state.added.clear();

            for (const JPH::BodyID id : state.awake) { settle_sleeping(state, id); }
            state.awake.clear();

            std::sort(state.changed.begin(), state.changed.end());
            state.step_contacts.clear();
            for (const u64 key : state.changed)
            {
                const auto it = state.pairs.find(key);
                pair_t& pair = it->second;
                pair.changed = false;
                if (pair.before == 0 && pair.touches > 0)
                {
                    state.step_contacts.push_back({
                        {&world, pair.a},
                        {&world, pair.b},
                        contact_phase_e::BEGIN, pair.point, pair.normal
                    });
                }
                else if (pair.before > 0 && pair.touches == 0)
                {
                    state.step_contacts.push_back({
                        {&world, pair.a},
                        {&world, pair.b},
                        contact_phase_e::END, {},
                        {}
                    });
                }
                if (pair.touches == 0) { state.pairs.erase(it); }
            }
            state.changed.clear();
            state.frame_contacts.insert(state.frame_contacts.end(), state.step_contacts.begin(),
                                        state.step_contacts.end());
        }

        // live body, or the pending one; null unless dynamic
        body_t* dynamic_body(world_t& world, ecs::entity_t entity)
        {
            if (!state_of(world) || !world.registry.valid(entity)) { return nullptr; }
            const rigidbody_t* rb = world.registry.try_get<rigidbody_t>(entity);
            if (!rb || rb->type != body_type_e::DYNAMIC) { return nullptr; }
            return &world.registry.get_or_emplace<body_t>(entity);
        }

        const body_t* existing_body(const world_t& world, ecs::entity_t entity)
        {
            if (!state_of(world) || !world.registry.valid(entity)) { return nullptr; }
            return world.registry.try_get<body_t>(entity);
        }

        JPH::EBackFaceMode back_face_mode(const query_filter_t& filter)
        { return filter.back_faces ? JPH::EBackFaceMode::CollideWithBackFaces : JPH::EBackFaceMode::IgnoreBackFaces; }

        // over max_distance; none for a zero direction or distance
        std::optional<JPH::RRayCast> jolt_ray(const ray_t& query, f32 max_distance)
        {
            const f32 length = tau::length(query.direction);
            if (max_distance <= 0.0f || length <= 0.0f) { return std::nullopt; }
            return JPH::RRayCast{to_jolt(query.origin), to_jolt(query.direction * (max_distance / length))};
        }

        class query_layers_t final : public JPH::ObjectLayerFilter
        {
          public:
            explicit query_layers_t(u32 mask) : m_mask(mask) {}
            bool ShouldCollide(JPH::ObjectLayer layer) const override
            { return ((m_mask >> user_layer(layer)) & 1u) != 0; }

          private:
            u32 m_mask;
        };

        class query_bodies_t final : public JPH::BodyFilter
        {
          public:
            query_bodies_t(const world_t& world, const query_filter_t& filter) : m_sensors(filter.sensors)
            {
                if (const body_t* body = existing_body(world, filter.ignore.id)) { m_ignore = body->id; }
            }
            bool ShouldCollide(const JPH::BodyID& id) const override { return id != m_ignore; }
            bool ShouldCollideLocked(const JPH::Body& body) const override { return m_sensors || !body.IsSensor(); }

          private:
            JPH::BodyID m_ignore;
            bool m_sensors;
        };

        void cast_ray(const world_t& world, const state_t& state, const JPH::RRayCast& ray,
                      const query_filter_t& filter, JPH::CastRayCollector& collector)
        {
            JPH::RayCastSettings settings;
            settings.mBackFaceModeTriangles = back_face_mode(filter);
            // a ray starting inside a convex shape hits at 0
            settings.mTreatConvexAsSolid = true;
            const query_layers_t layers(filter.layers);
            const query_bodies_t bodies(world, filter);
            state.system.GetNarrowPhaseQuery().CastRay(ray, settings, collector, {}, layers, bodies);
        }

        ray_hit_t make_hit(world_t& world, const state_t& state, const JPH::RRayCast& ray, const JPH::BodyID& id,
                           const JPH::SubShapeID& sub_shape, f32 fraction, f32 max_distance)
        {
            ray_hit_t hit;
            hit.entity.world = &world;
            const JPH::RVec3 point = ray.GetPointOnRay(fraction);
            hit.point = from_jolt(point);
            hit.distance = fraction * max_distance;

            JPH::BodyLockRead lock(state.system.GetBodyLockInterface(), id);
            if (lock.Succeeded())
            {
                const JPH::Body& body = lock.GetBody();
                hit.entity.id = entity_of(body.GetUserData());
                hit.normal = from_jolt(body.GetWorldSpaceSurfaceNormal(sub_shape, point));
            }
            return hit;
        }

        void overlapping(world_t& world, const JPH::Shape& shape, JPH::RMat44Arg at, std::vector<entity_ref_t>& out,
                         const query_filter_t& filter)
        {
            out.clear();
            const state_t* state = state_of(world);
            if (!state) { return; }

            JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> collector;
            const query_layers_t layers(filter.layers);
            const query_bodies_t bodies(world, filter);
            JPH::CollideShapeSettings settings;
            settings.mBackFaceMode = back_face_mode(filter);
            state->system.GetNarrowPhaseQuery().CollideShape(&shape, JPH::Vec3::sReplicate(1.0f), at, settings,
                                                             JPH::RVec3::sZero(), collector, {}, layers, bodies);

            const JPH::BodyInterface& body_interface = state->system.GetBodyInterface();
            for (const JPH::CollideShapeResult& hit : collector.mHits)
            {
                const entity_ref_t entity{&world, entity_of(body_interface.GetUserData(hit.mBodyID2))};
                if (entity.id != ecs::NULL_ENTITY && std::find(out.begin(), out.end(), entity) == out.end())
                {
                    out.push_back(entity);
                }
            }
        }
    } // namespace

    void create(world_t& world)
    {
        if (world_access_t::physics_state(world)) { return; }
        acquire_jolt();

        state_t* state = new state_t();
        state->system.Init(65536, 0, 65536, 10240, state->bp_layers, state->object_vs_bp, state->layer_pairs);
        state->system.SetContactListener(&state->contact_listener);
        state->system.SetBodyActivationListener(&state->activation_listener);

        world_access_t::physics_state(world) = state;
        world.registry.ctx().emplace<state_t*>(state);
        world.registry.on_destroy<body_t>().connect<&on_body_destroyed>();
    }

    void destroy(world_t& world)
    {
        state_t* state = world_access_t::physics_state(world);
        if (!state) { return; }

        stop(world);
        world.registry.on_destroy<body_t>().disconnect<&on_body_destroyed>();
        world.registry.ctx().erase<state_t*>();
        world_access_t::physics_state(world) = nullptr;
        delete state;

        release_jolt();
    }

    void begin_step(world_t& world)
    {
        state_t* state = state_of(world);
        if (!state) { return; }

        ecs::registry_t& reg = world.registry;
        JPH::BodyInterface& bodies = state->system.GetBodyInterface();

        // the rigidbody or transform went (removed, turned off)
        std::vector<ecs::entity_t>& orphans = state->entities;
        orphans.clear();
        for (const ecs::entity_t entity : reg.view<body_t>())
        {
            if (!reg.all_of<rigidbody_t, transform_t>(entity)) { orphans.push_back(entity); }
        }
        reg.remove<body_t>(orphans.begin(), orphans.end());
        reg.remove<shown_pose_t>(orphans.begin(), orphans.end());

        for (auto [entity, rb, transform] : reg.view<rigidbody_t, transform_t>().each())
        {
            body_t& body = reg.get_or_emplace<body_t>(entity);
            const placement_t at = placement(reg, entity, transform);

            if (!body.id.IsInvalid() && !same_settings(body.settings, rb))
            {
                if (!body.set_linear) { body.linear_velocity = from_jolt(bodies.GetLinearVelocity(body.id)); }
                if (!body.set_angular) { body.angular_velocity = from_jolt(bodies.GetAngularVelocity(body.id)); }
                body.set_linear = body.set_angular = true;
                remove_body(*state, body.id);
                body.id = JPH::BodyID();
            }

            if (body.id.IsInvalid())
            {
                create_body(*state, reg, entity, rb, transform, body, at);
                continue;
            }

            const shape_t shape = shape_of(reg, entity, at.scale, rb.type);
            if (!same_shape(body.shape, shape))
            {
                report_refused(reg, entity, shape);
                replace_shape(*state, rb, body, shape);
            }

            body.previous = local_pose(transform);
        }

        state->in_fixed_step = true;
    }

    void step(world_t& world, f32 dt)
    {
        state_t* state = state_of(world);
        if (!state) { return; }
        state->in_fixed_step = false;

        ecs::registry_t& reg = world.registry;
        JPH::BodyInterface& bodies = state->system.GetBodyInterfaceNoLock();

        for (auto [entity, rb, transform, body] : reg.view<rigidbody_t, transform_t, body_t>().each())
        {
            if (body.id.IsInvalid()) { continue; }

            if (rb.type == body_type_e::DYNAMIC)
            {
                if (!same_pose(local_pose(transform), {body.position, body.rotation}))
                {
                    teleport(*state, body.id, placement(reg, entity, transform).pose, JPH::EActivation::Activate);
                    body.position = transform.local_position;
                    body.rotation = transform.local_rotation;
                    body.previous = local_pose(transform);
                }
                continue;
            }

            const pose_t pose = placement(reg, entity, transform).pose;
            const bool moved = !same_pose(pose, {body.position, body.rotation});
            if (rb.type == body_type_e::KINEMATIC)
            {
                if (moved || bodies.IsActive(body.id))
                {
                    bodies.MoveKinematic(body.id, to_jolt(pose.position), to_jolt(pose.rotation), dt);
                }
            }
            else if (moved)
            {
                teleport(*state, body.id, pose, JPH::EActivation::DontActivate);
                body.previous = local_pose(transform);
            }
            body.position = pose.position;
            body.rotation = pose.rotation;
        }

        // awake when the update starts: Jolt finds all their contacts in it
        {
            std::scoped_lock lock(state->activation_listener.mutex);
            state->awake.swap(state->activation_listener.activated);
        }
        state->awake.insert(state->awake.end(), state->woke.begin(), state->woke.end());
        state->woke.clear();

        state->system.Update(dt, 1, &state->temp_allocator, &state->jobs);

        {
            std::scoped_lock lock(state->activation_listener.mutex);
            state->woke.swap(state->activation_listener.activated);
        }

        // where the step moved them (including bodies falling asleep)
        for (auto [entity, rb, transform, body] : reg.view<rigidbody_t, transform_t, body_t>().each())
        {
            if (!body.id.IsInvalid() && rb.type == body_type_e::DYNAMIC)
            {
                const bool active = bodies.IsActive(body.id);
                if (active || body.was_active)
                {
                    JPH::RVec3 position;
                    JPH::Quat rotation;
                    bodies.GetPositionAndRotation(body.id, position, rotation);
                    set_local_pose(reg, entity, transform, {from_jolt(position), from_jolt(rotation)});
                    body.position = transform.local_position;
                    body.rotation = transform.local_rotation;
                }
                body.was_active = active;
            }
            body.current = local_pose(transform);
        }

        update_contacts(world, *state);
    }

    void interpolate(world_t& world)
    {
        state_t* state = state_of(world);
        if (!state) { return; }

        ecs::registry_t& reg = world.registry;
        const f32 alpha = std::clamp(world.tick().fixed_alpha, 0.0f, 1.0f);
        std::vector<ecs::entity_t>& snapped = state->entities;
        snapped.clear();

        for (auto [entity, rb, transform, body] : reg.view<rigidbody_t, transform_t, body_t>().each())
        {
            // moved since the step (shown at once) or not shown between steps
            if (!rb.interpolate || rb.type == body_type_e::STATIC || body.id.IsInvalid() ||
                !same_pose(local_pose(transform), body.current))
            {
                if (body.shown) { snapped.push_back(entity); }
                body.shown = false;
                continue;
            }

            const pose_t shown = blend(body.previous, body.current, alpha);
            reg.emplace_or_replace<shown_pose_t>(entity, shown.position, shown.rotation);
            body.shown = true;
        }
        reg.remove<shown_pose_t>(snapped.begin(), snapped.end());
    }

    void end_frame(world_t& world)
    {
        if (state_t* state = state_of(world)) { state->frame_contacts.clear(); }
    }

    void stop(world_t& world)
    {
        state_t* state = state_of(world);
        if (!state) { return; }

        state->stopping = true;
        world.registry.clear<body_t>();
        state->stopping = false;
        world.registry.clear<shown_pose_t>();
        state->touches.clear();
        state->pairs.clear();
        state->sleeping.clear();
        state->removed.clear();
        state->woke.clear();
        state->step_contacts.clear();
        state->frame_contacts.clear();
        state->in_fixed_step = false;

        {
            std::scoped_lock lock(state->contact_listener.mutex);
            state->contact_listener.added.clear();
            state->contact_listener.removed.clear();
        }
        std::scoped_lock lock(state->activation_listener.mutex);
        state->activation_listener.activated.clear();
    }
} // namespace tau::physics::detail

namespace tau::physics
{
    using detail::body_t;
    using detail::state_t;

    std::span<const contact_t> contacts(const world_t& world)
    {
        const state_t* state = detail::state_of(world);
        if (!state) { return {}; }
        return state->in_fixed_step ? state->step_contacts : state->frame_contacts;
    }

    std::optional<ray_hit_t> raycast(world_t& world, const ray_t& query, f32 max_distance, const query_filter_t& filter)
    {
        const state_t* state = detail::state_of(world);
        const std::optional<JPH::RRayCast> ray = detail::jolt_ray(query, max_distance);
        if (!state || !ray) { return std::nullopt; }

        JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> collector;
        detail::cast_ray(world, *state, *ray, filter, collector);
        if (!collector.HadHit()) { return std::nullopt; }

        const JPH::RayCastResult& hit = collector.mHit;
        return detail::make_hit(world, *state, *ray, hit.mBodyID, hit.mSubShapeID2, hit.mFraction, max_distance);
    }

    void raycast_all(world_t& world, const ray_t& query, f32 max_distance, std::vector<ray_hit_t>& out,
                     const query_filter_t& filter)
    {
        out.clear();
        const state_t* state = detail::state_of(world);
        const std::optional<JPH::RRayCast> ray = detail::jolt_ray(query, max_distance);
        if (!state || !ray) { return; }

        JPH::AllHitCollisionCollector<JPH::CastRayCollector> collector;
        detail::cast_ray(world, *state, *ray, filter, collector);
        collector.Sort();

        for (const JPH::RayCastResult& result : collector.mHits)
        {
            out.push_back(detail::make_hit(world, *state, *ray, result.mBodyID, result.mSubShapeID2, result.mFraction,
                                           max_distance));
        }
    }

    void overlap_sphere(world_t& world, const vec3& center, f32 radius, std::vector<entity_ref_t>& out,
                        const query_filter_t& filter)
    {
        JPH::SphereShape sphere(std::max(radius, detail::MIN_DIMENSION));
        sphere.SetEmbedded();
        detail::overlapping(world, sphere, JPH::RMat44::sTranslation(detail::to_jolt(center)), out, filter);
    }

    void overlap_box(world_t& world, const vec3& center, const vec3& half_extents, const quat& rotation,
                     std::vector<entity_ref_t>& out, const query_filter_t& filter)
    {
        const vec3 half = {std::max(std::abs(half_extents.x), detail::MIN_DIMENSION),
                           std::max(std::abs(half_extents.y), detail::MIN_DIMENSION),
                           std::max(std::abs(half_extents.z), detail::MIN_DIMENSION)};
        JPH::BoxShape box(detail::to_jolt(half), detail::convex_radius(half));
        box.SetEmbedded();
        detail::overlapping(world, box,
                            JPH::RMat44::sRotationTranslation(detail::to_jolt(rotation), detail::to_jolt(center)), out,
                            filter);
    }

    vec3 linear_velocity(entity_ref_t ref)
    {
        const body_t* body = ref.world ? detail::existing_body(*ref.world, ref.id) : nullptr;
        if (!body) { return {}; }
        if (body->id.IsInvalid()) { return body->set_linear ? body->linear_velocity : vec3{}; }
        return detail::from_jolt(detail::state_of(*ref.world)->system.GetBodyInterface().GetLinearVelocity(body->id));
    }

    void set_linear_velocity(entity_ref_t ref, const vec3& velocity)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid())
        {
            body->linear_velocity = velocity;
            body->set_linear = true;
            return;
        }
        detail::state_of(*ref.world)->system.GetBodyInterface().SetLinearVelocity(body->id, detail::to_jolt(velocity));
    }

    vec3 angular_velocity(entity_ref_t ref)
    {
        const body_t* body = ref.world ? detail::existing_body(*ref.world, ref.id) : nullptr;
        if (!body) { return {}; }
        if (body->id.IsInvalid()) { return body->set_angular ? body->angular_velocity : vec3{}; }
        return detail::from_jolt(detail::state_of(*ref.world)->system.GetBodyInterface().GetAngularVelocity(body->id));
    }

    void set_angular_velocity(entity_ref_t ref, const vec3& velocity)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid())
        {
            body->angular_velocity = velocity;
            body->set_angular = true;
            return;
        }
        detail::state_of(*ref.world)->system.GetBodyInterface().SetAngularVelocity(body->id, detail::to_jolt(velocity));
    }

    void add_force(entity_ref_t ref, const vec3& force)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid()) { body->force += force; }
        else
        {
            detail::state_of(*ref.world)->system.GetBodyInterface().AddForce(body->id, detail::to_jolt(force));
        }
    }

    void add_torque(entity_ref_t ref, const vec3& torque)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid()) { body->torque += torque; }
        else
        {
            detail::state_of(*ref.world)->system.GetBodyInterface().AddTorque(body->id, detail::to_jolt(torque));
        }
    }

    void add_impulse(entity_ref_t ref, const vec3& impulse)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid()) { body->impulse += impulse; }
        else
        {
            detail::state_of(*ref.world)->system.GetBodyInterface().AddImpulse(body->id, detail::to_jolt(impulse));
        }
    }

    void add_angular_impulse(entity_ref_t ref, const vec3& impulse)
    {
        body_t* body = ref.world ? detail::dynamic_body(*ref.world, ref.id) : nullptr;
        if (!body) { return; }
        if (body->id.IsInvalid()) { body->angular_impulse += impulse; }
        else
        {
            detail::state_of(*ref.world)
                ->system.GetBodyInterface()
                .AddAngularImpulse(body->id, detail::to_jolt(impulse));
        }
    }

    void set_layers_collide(world_t& world, u32 a, u32 b, bool collide)
    {
        state_t* state = detail::state_of(world);
        if (!state || a >= MAX_LAYERS || b >= MAX_LAYERS) { return; }

        std::array<u32, MAX_LAYERS>& collides = state->layer_pairs.collides;
        if (collide)
        {
            collides[a] |= 1u << b;
            collides[b] |= 1u << a;
        }
        else
        {
            collides[a] &= ~(1u << b);
            collides[b] &= ~(1u << a);
        }
    }

    bool layers_collide(const world_t& world, u32 a, u32 b)
    {
        const state_t* state = detail::state_of(world);
        if (!state || a >= MAX_LAYERS || b >= MAX_LAYERS) { return false; }
        return ((state->layer_pairs.collides[a] >> b) & 1u) != 0;
    }

    void set_gravity(world_t& world, const vec3& gravity)
    {
        if (state_t* state = detail::state_of(world)) { state->system.SetGravity(detail::to_jolt(gravity)); }
    }

    vec3 gravity(const world_t& world)
    {
        const state_t* state = detail::state_of(world);
        return state ? detail::from_jolt(state->system.GetGravity()) : vec3{};
    }
} // namespace tau::physics
