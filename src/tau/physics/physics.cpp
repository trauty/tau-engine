#include "tau/physics/physics.h"

#include "tau/components/tag.h"
#include "tau/log.h"
#include "tau/physics/physics_internal.h"
#include "tau/physics/state.h"
#include "tau/render/overlay.h"
#include "tau/world.h"

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/IssueReporting.h>
#include <Jolt/Core/Memory.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/RegisterTypes.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace tau::physics::detail
{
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

        JPH::EMotionQuality motion_quality(const rigidbody_t& rb)
        { return rb.continuous ? JPH::EMotionQuality::LinearCast : JPH::EMotionQuality::Discrete; }

        // the locks as Jolt's allowed axes; all six lock nothing (reported)
        JPH::EAllowedDOFs allowed_dofs(const rigidbody_t& rb)
        {
            u32 locked = (rb.lock_position & 7u) | ((rb.lock_rotation & 7u) << 3);
            if (locked == 0x3fu) { locked = 0; }
            return static_cast<JPH::EAllowedDOFs>(0x3fu & ~locked);
        }

        bool all_locked(const rigidbody_t& rb)
        { return rb.type == body_type_e::DYNAMIC && (rb.lock_position & 7u) == 7u && (rb.lock_rotation & 7u) == 7u; }

        // all but interpolate, which the body doesn't hold
        bool same_settings(const rigidbody_t& a, const rigidbody_t& b)
        {
            return a.type == b.type && a.sensor == b.sensor && a.continuous == b.continuous && same(a.mass, b.mass) &&
                   same(a.friction, b.friction) && same(a.restitution, b.restitution) &&
                   same(a.linear_damping, b.linear_damping) && same(a.angular_damping, b.angular_damping) &&
                   same(a.gravity_scale, b.gravity_scale) && a.lock_position == b.lock_position &&
                   a.lock_rotation == b.lock_rotation;
        }

        void report_locks(const ecs::registry_t& reg, ecs::entity_t entity, body_t& body, const rigidbody_t& rb)
        {
            const bool all = all_locked(rb);
            if (all && !body.reported_locks)
            {
                TAU_LOG_ERROR("PHYSICS", "{}: every axis locked, the locks are ignored: make it kinematic or static",
                              name_of(reg, entity));
            }
            body.reported_locks = all;
        }

        // at the top: the locals
        placement_t placement_of(const transform_t& transform)
        {
            return {
                {transform.local_position, transform.local_rotation},
                transform.local_scale
            };
        }

        placement_t placement_in(const mat4& parent_world, const transform_t& transform)
        {
            return {
                {transform_point(parent_world, transform.local_position),
                 rotation_of(parent_world) * transform.local_rotation},
                scale_of(parent_world) * transform.local_scale
            };
        }

        void set_local_pose_under(const mat4& parent_world, transform_t& transform, const pose_t& world)
        {
            transform.local_position = transform_point(inverse(parent_world), world.position);
            transform.local_rotation = normalize(inverse(rotation_of(parent_world)) * world.rotation);
        }

        void set_local_pose(transform_t& transform, const pose_t& world)
        {
            transform.local_position = world.position;
            transform.local_rotation = world.rotation;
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

        // the parts' compound, sub-shape user data their index; one built part: its shape alone
        JPH::RefConst<JPH::Shape> build_parts(std::span<const part_t> parts)
        {
            JPH::StaticCompoundShapeSettings settings;
            for (u32 i = 0; i < parts.size(); i++)
            {
                if (parts[i].shape.kind == shape_kind_e::EMPTY) { continue; }
                settings.AddShape(to_jolt(parts[i].pose.position), to_jolt(parts[i].pose.rotation),
                                  build_shape(parts[i].shape).GetPtr(), i);
            }
            if (settings.mSubShapes.empty()) { return new JPH::EmptyShape(); }

            const JPH::ShapeSettings::ShapeResult result = settings.Create();
            if (result.HasError())
            {
                TAU_LOG_ERROR("PHYSICS", "A compound of {} colliders failed, it collides as nothing: {}",
                              settings.mSubShapes.size(), result.GetError());
                return new JPH::EmptyShape();
            }
            return result.Get();
        }

        // no volume of their own: no mass either
        bool has_triangles(const shape_t& shape, std::span<const part_t> parts)
        {
            if (parts.empty()) { return shape.kind == shape_kind_e::TRIANGLES; }
            return std::any_of(parts.begin(), parts.end(),
                               [](const part_t& part) { return part.shape.kind == shape_kind_e::TRIANGLES; });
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

        void drop_touch(state_t& state, std::unordered_map<JPH::SubShapeIDPair, part_touch_t>::iterator touch)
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
            if (!state.removed.empty()) { drop_character_touches(state, world.registry, state.removed); }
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
                    pair.collider_a = collider_of(world.registry, a, *bodies.GetShape(add.key.GetBody1ID()),
                                                  add.key.GetSubShapeID1());
                    pair.collider_b = collider_of(world.registry, b, *bodies.GetShape(add.key.GetBody2ID()),
                                                  add.key.GetSubShapeID2());
                    pair.point = add.point;
                    pair.normal = add.normal;
                    pair.speed = add.speed;
                }
                else if (pair.before == 0) { pair.speed = std::max(pair.speed, add.speed); }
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
                const bool begins = pair.before == 0 && pair.touches > 0;
                if (begins || (pair.before > 0 && pair.touches == 0))
                {
                    state.step_contacts.push_back({
                        {&world, pair.a},
                        {&world, pair.b},
                        {&world, pair.collider_a},
                        {&world, pair.collider_b},
                        begins ? contact_phase_e::BEGIN : contact_phase_e::END,
                        begins ? pair.point : vec3{},
                        begins ? pair.normal : vec3{},
                        begins ? pair.speed : 0.0f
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

        // the entity's own body, else the one it is a part of
        const body_t* body_of(const world_t& world, ecs::entity_t entity)
        {
            if (const body_t* body = existing_body(world, entity)) { return body; }
            if (!state_of(world) || !world.registry.valid(entity)) { return nullptr; }
            const ecs::entity_t owner = owner_of(world.registry, transform_system::links_view(world.registry), entity);
            return owner != ecs::NULL_ENTITY ? world.registry.try_get<body_t>(owner) : nullptr;
        }

        vec3 velocity(entity_ref_t ref, bool angular)
        {
            const body_t* body = ref.world ? existing_body(*ref.world, ref.id) : nullptr;
            if (!body) { return {}; }
            if (body->id.IsInvalid())
            {
                const body_input_t* in = ref.world->registry.try_get<body_input_t>(ref.id);
                if (!in) { return {}; }
                if (angular) { return in->set_angular ? in->angular_velocity : vec3{}; }
                return in->set_linear ? in->linear_velocity : vec3{};
            }
            const JPH::BodyInterface& bodies = state_of(*ref.world)->system.GetBodyInterface();
            return from_jolt(angular ? bodies.GetAngularVelocity(body->id) : bodies.GetLinearVelocity(body->id));
        }

        // dynamic only; before its body exists: set when it is made
        void set_velocity(entity_ref_t ref, const vec3& velocity, bool angular)
        {
            body_t* body = ref.world ? dynamic_body(*ref.world, ref.id) : nullptr;
            if (!body) { return; }
            if (body->id.IsInvalid())
            {
                body_input_t& in = ref.world->registry.get_or_emplace<body_input_t>(ref.id);
                (angular ? in.angular_velocity : in.linear_velocity) = velocity;
                (angular ? in.set_angular : in.set_linear) = true;
                return;
            }
            JPH::BodyInterface& bodies = state_of(*ref.world)->system.GetBodyInterface();
            if (angular) { bodies.SetAngularVelocity(body->id, to_jolt(velocity)); }
            else
            {
                bodies.SetLinearVelocity(body->id, to_jolt(velocity));
            }
        }

        // where a force waits for its body (accelerations for the step)
        vec3& pending(body_input_t& in, force_e mode, bool angular)
        {
            switch (mode)
            {
            case force_e::FORCE: return angular ? in.torque : in.force;
            case force_e::ACCELERATION: return angular ? in.angular_acceleration : in.acceleration;
            case force_e::IMPULSE: return angular ? in.angular_impulse : in.impulse;
            case force_e::VELOCITY_CHANGE: break;
            }
            return angular ? in.angular_velocity_change : in.velocity_change;
        }

        // a force or torque on a dynamic body
        void add(entity_ref_t ref, const vec3& value, force_e mode, bool angular)
        {
            body_t* body = ref.world ? dynamic_body(*ref.world, ref.id) : nullptr;
            if (!body) { return; }
            if (body->id.IsInvalid() || mode == force_e::ACCELERATION)
            {
                pending(ref.world->registry.get_or_emplace<body_input_t>(ref.id), mode, angular) += value;
                return;
            }

            JPH::BodyInterface& bodies = state_of(*ref.world)->system.GetBodyInterface();
            const JPH::Vec3 v = to_jolt(value);
            switch (mode)
            {
            case force_e::FORCE:
                if (angular) { bodies.AddTorque(body->id, v); }
                else
                {
                    bodies.AddForce(body->id, v);
                }
                break;
            case force_e::IMPULSE:
                if (angular) { bodies.AddAngularImpulse(body->id, v); }
                else
                {
                    bodies.AddImpulse(body->id, v);
                }
                break;
            case force_e::VELOCITY_CHANGE:
                if (angular) { bodies.AddLinearAndAngularVelocity(body->id, JPH::Vec3::sZero(), v); }
                else
                {
                    bodies.AddLinearVelocity(body->id, v);
                }
                break;
            case force_e::ACCELERATION: break;
            }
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
                if (const body_t* body = body_of(world, filter.ignore.id)) { m_ignore = body->id; }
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

        // the body and collider hit; surface_normal: the surface's normal at point (rays), else the caller sets one
        hit_t make_hit(world_t& world, const state_t& state, const JPH::BodyID& id, const JPH::SubShapeID& sub_shape,
                       JPH::RVec3Arg point, f32 distance, bool surface_normal)
        {
            hit_t hit;
            hit.body.world = &world;
            hit.collider.world = &world;
            hit.point = from_jolt(point);
            hit.distance = distance;

            JPH::BodyLockRead lock(state.system.GetBodyLockInterface(), id);
            if (lock.Succeeded())
            {
                const JPH::Body& body = lock.GetBody();
                hit.body.id = entity_of(body.GetUserData());
                hit.collider.id = collider_of(world.registry, hit.body.id, *body.GetShape(), sub_shape);
                if (surface_normal) { hit.normal = from_jolt(body.GetWorldSpaceSurfaceNormal(sub_shape, point)); }
            }
            return hit;
        }

        hit_t ray_hit(world_t& world, const state_t& state, const JPH::RRayCast& ray, const JPH::RayCastResult& result,
                      f32 max_distance)
        {
            return make_hit(world, state, result.mBodyID, result.mSubShapeID2, ray.GetPointOnRay(result.mFraction),
                            result.mFraction * max_distance, true);
        }

        // the contact's normal: at an edge or a corner it points from there to the shape
        hit_t cast_hit(world_t& world, const state_t& state, const JPH::ShapeCastResult& result, f32 max_distance)
        {
            hit_t hit = make_hit(world, state, result.mBodyID2, result.mSubShapeID2, result.mContactPointOn2,
                                 result.mFraction * max_distance, false);
            if (!result.mPenetrationAxis.IsNearZero())
            {
                hit.normal = -from_jolt(result.mPenetrationAxis.Normalized());
            }
            return hit;
        }

        void overlapping(world_t& world, const JPH::Shape& shape, JPH::RMat44Arg at, std::vector<overlap_t>& out,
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

            for (const JPH::CollideShapeResult& hit : collector.mHits)
            {
                const JPH::BodyLockRead lock(state->system.GetBodyLockInterface(), hit.mBodyID2);
                if (!lock.Succeeded()) { continue; }
                const JPH::Body& body = lock.GetBody();
                const ecs::entity_t owner = entity_of(body.GetUserData());
                if (owner == ecs::NULL_ENTITY) { continue; }

                const overlap_t found{
                    {&world, owner},
                    {&world, collider_of(world.registry, owner, *body.GetShape(), hit.mSubShapeID2)}
                };
                if (std::none_of(out.begin(), out.end(),
                                 [&](const overlap_t& o) { return o.collider == found.collider; }))
                {
                    out.push_back(found);
                }
            }
        }

        // the query's shape built on the stack, given to fn with its centre-of-mass transform; a capsule no taller than
        // its caps is a sphere
        template <typename F>
        void with_query_shape(const query_shape_t& query, F&& fn)
        {
            const JPH::RMat44 at = JPH::RMat44::sRotationTranslation(to_jolt(query.rotation), to_jolt(query.position));
            const f32 radius = std::max(std::abs(query.radius), MIN_DIMENSION);
            switch (query.shape)
            {
            case query_shape_e::BOX:
            {
                const vec3 half = {std::max(std::abs(query.size.x) * 0.5f, MIN_DIMENSION),
                                   std::max(std::abs(query.size.y) * 0.5f, MIN_DIMENSION),
                                   std::max(std::abs(query.size.z) * 0.5f, MIN_DIMENSION)};
                JPH::BoxShape box(to_jolt(half), convex_radius(half));
                box.SetEmbedded();
                fn(static_cast<const JPH::Shape&>(box), at);
                return;
            }
            case query_shape_e::CAPSULE:
            {
                const f32 half_height = std::abs(query.height) * 0.5f - radius;
                if (half_height <= 0.0f) { break; }
                JPH::CapsuleShape capsule(half_height, radius);
                capsule.SetEmbedded();
                fn(static_cast<const JPH::Shape&>(capsule), at);
                return;
            }
            case query_shape_e::SPHERE: break;
            }
            JPH::SphereShape sphere(radius);
            sphere.SetEmbedded();
            fn(static_cast<const JPH::Shape&>(sphere), at);
        }

        // over max_distance; false for a zero direction or distance
        bool cast_shape(const world_t& world, const state_t& state, const query_shape_t& query, const vec3& direction,
                        f32 max_distance, const query_filter_t& filter, JPH::CastShapeCollector& collector)
        {
            const f32 length = tau::length(direction);
            if (max_distance <= 0.0f || length <= 0.0f) { return false; }
            const JPH::Vec3 sweep = to_jolt(direction * (max_distance / length));
            with_query_shape(query,
                             [&](const JPH::Shape& shape, JPH::RMat44Arg at)
                             {
                                 const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(
                                     &shape, JPH::Vec3::sReplicate(1.0f), at, sweep);
                                 JPH::ShapeCastSettings settings;
                                 settings.mBackFaceModeTriangles = back_face_mode(filter);
                                 // starting inside: the deepest point's contact, not any
                                 settings.mReturnDeepestPoint = true;
                                 const query_layers_t layers(filter.layers);
                                 const query_bodies_t bodies(world, filter);
                                 state.system.GetNarrowPhaseQuery().CastShape(cast, settings, JPH::RVec3::sZero(),
                                                                              collector, {}, layers, bodies);
                             });
            return true;
        }

        const rigidbody_t& implicit_static()
        {
            static const rigidbody_t rb = []
            {
                rigidbody_t r;
                r.type = body_type_e::STATIC;
                return r;
            }();
            return rb;
        }

        // a rigidbody's changed settings on its live body: it keeps its id, contacts and sleep; false: static <->
        // moving, a rebuild
        bool apply_settings(state_t& state, const ecs::registry_t& reg, ecs::entity_t entity, ecs::entity_t parent,
                            const placement_t& at, const transform_t& transform, body_t& body, const rigidbody_t& rb)
        {
            const rigidbody_t& was = body.settings;
            if ((was.type == body_type_e::STATIC) != (rb.type == body_type_e::STATIC)) { return false; }

            JPH::BodyInterface& bodies = state.system.GetBodyInterface();
            const bool dynamic = rb.type == body_type_e::DYNAMIC;
            report_locks(reg, entity, body, rb);
            {
                const JPH::BodyLockWrite lock(state.system.GetBodyLockInterface(), body.id);
                if (!lock.Succeeded()) { return false; }
                JPH::Body& jolt = lock.GetBody();
                jolt.SetIsSensor(rb.sensor);
                jolt.SetCollideKinematicVsNonDynamic(rb.sensor && rb.type == body_type_e::KINEMATIC);
                jolt.SetFriction(rb.friction);
                jolt.SetRestitution(rb.restitution);
                if (JPH::MotionProperties* motion = jolt.GetMotionPropertiesUnchecked())
                {
                    motion->SetLinearDamping(rb.linear_damping);
                    motion->SetAngularDamping(rb.angular_damping);
                    motion->SetGravityFactor(rb.gravity_scale);
                    // a dynamic body's mass and locks from its shape, as at its creation
                    if (dynamic && (was.type != rb.type || !same(was.mass, rb.mass) ||
                                    was.lock_position != rb.lock_position || was.lock_rotation != rb.lock_rotation))
                    {
                        JPH::MassProperties mass = jolt.GetShape()->GetMassProperties();
                        mass.ScaleToMass(std::max(rb.mass, MIN_MASS));
                        motion->SetMassProperties(allowed_dofs(rb), mass);
                        motion->SetLinearVelocityClamped(motion->GetLinearVelocity());
                        motion->SetAngularVelocityClamped(motion->GetAngularVelocity());
                    }
                }
            }
            if (was.sensor != rb.sensor) { bodies.InvalidateContactCache(body.id); }
            if (was.continuous != rb.continuous) { bodies.SetMotionQuality(body.id, motion_quality(rb)); }
            if (was.type != rb.type)
            {
                bodies.SetMotionType(body.id, motion_type(rb.type), JPH::EActivation::Activate);
                // dynamic keeps its locals under its parent, kinematic its world pose
                body.parent = dynamic ? parent_frame(reg, parent) : parent_frame_t{};
                body.position = dynamic ? transform.local_position : at.pose.position;
                body.rotation = dynamic ? transform.local_rotation : at.pose.rotation;
                body.was_active = true;
            }
            // what rests on it or against it feels the change too
            wake(state, bounds(state, body.id));
            body.settings = rb;
            return true;
        }

        // creates the body or brings it up to its rigidbody, colliders and parts; true: it has its own collider
        bool refresh_body(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                          ecs::entity_t entity, const rigidbody_t& rb, const transform_t& transform)
        {
            JPH::BodyInterface& bodies = state.system.GetBodyInterface();
            body_t& body = reg.get_or_emplace<body_t>(entity);
            const transform_system::links_t links = transform_system::links(hierarchy, entity);
            const bool both = state.characters && reg.all_of<character_t>(entity);
            if (both && !body.reported_both)
            {
                TAU_LOG_ERROR("PHYSICS", "{}: a rigidbody and a character, it moves as a rigidbody",
                              name_of(reg, entity));
            }
            body.reported_both = both;
            const placement_t at = placement_under(reg, links.parent, transform);

            if (!body.id.IsInvalid() && !same_settings(body.settings, rb) &&
                !apply_settings(state, reg, entity, links.parent, at, transform, body, rb))
            {
                body_input_t& in = reg.get_or_emplace<body_input_t>(entity);
                if (!in.set_linear) { in.linear_velocity = from_jolt(bodies.GetLinearVelocity(body.id)); }
                if (!in.set_angular) { in.angular_velocity = from_jolt(bodies.GetAngularVelocity(body.id)); }
                in.set_linear = in.set_angular = true;
                remove_body(state, body.id);
                body.id = JPH::BodyID();
            }

            const collider_t* own = reg.try_get<collider_t>(entity);
            std::vector<part_t>& parts = state.parts;
            parts_of(reg, entity, links.first_child, at.scale, rb.type, parts);
            const shape_t shape =
                parts.empty() ? shape_of(own, !own && collider_off(reg, entity), at.scale, rb.type) : shape_t{};
            const u32 layer = own ? own->layer : parts.empty() ? 0 : parts.front().layer;

            if (body.id.IsInvalid())
            {
                create_body(state, reg, entity, rb, transform, body, at, shape, parts, layer);
                return own != nullptr;
            }

            if (!same_shape(body.shape, shape) || !same_parts(body.parts, parts))
            {
                report_shape(reg, entity, body, shape, parts, layer);
                replace_shape(state, rb, body, shape, parts);
            }
            if (layer != body.layer)
            {
                bodies.SetObjectLayer(body.id, object_layer(layer, rb.type != body_type_e::STATIC));
                body.layer = layer;
            }

            body.previous = local_pose(transform);
            return own != nullptr;
        }

        // a static body follows its transform and the ones above it
        void follow(state_t& state, ecs::registry_t& reg, ecs::entity_t entity, const transform_t& transform,
                    body_t& body)
        {
            const pose_t pose = placement(reg, entity, transform).pose;
            if (!same(pose, {body.position, body.rotation}))
            {
                teleport(state, body.id, pose, JPH::EActivation::DontActivate);
                body.previous = local_pose(transform);
            }
            body.position = pose.position;
            body.rotation = pose.rotation;
        }

        // parented dynamic bodies after the step, each after the bodies above it: a parent physics moved leaves them
        // where they are
        void take_in_parented(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy)
        {
            const JPH::BodyInterface& bodies = state.system.GetBodyInterfaceNoLock();
            for (auto& [depth, entity] : state.by_depth)
            {
                depth = 0;
                for (ecs::entity_t e = entity; (e = transform_system::links(hierarchy, e).parent) != ecs::NULL_ENTITY;)
                {
                    depth++;
                }
            }
            std::stable_sort(state.by_depth.begin(), state.by_depth.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });

            for (const auto& [depth, entity] : state.by_depth)
            {
                transform_t& transform = reg.get<transform_t>(entity);
                body_t& body = reg.get<body_t>(entity);
                const parent_frame_t parent = parent_frame(reg, body.parent.entity);
                const bool active = bodies.IsActive(body.id);
                if (active || body.was_active || !same(parent, body.parent))
                {
                    JPH::RVec3 position;
                    JPH::Quat rotation;
                    bodies.GetPositionAndRotation(body.id, position, rotation);
                    set_local_pose_under(parent.world, transform, {from_jolt(position), from_jolt(rotation)});
                    body.position = transform.local_position;
                    body.rotation = transform.local_rotation;
                }
                body.parent = parent;
                body.was_active = active;
                body.current = local_pose(transform);
            }
            state.by_depth.clear();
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

    parent_frame_t parent_frame(const ecs::registry_t& reg, ecs::entity_t parent)
    {
        parent_frame_t frame{parent, {}};
        if (parent != ecs::NULL_ENTITY) { frame.world = transform_system::world_matrix(reg, parent); }
        return frame;
    }

    placement_t placement(const parent_frame_t& parent, const transform_t& transform)
    { return parent.entity == ecs::NULL_ENTITY ? placement_of(transform) : placement_in(parent.world, transform); }

    placement_t placement_under(const ecs::registry_t& reg, ecs::entity_t parent, const transform_t& transform)
    {
        return parent == ecs::NULL_ENTITY ? placement_of(transform)
                                          : placement_in(transform_system::world_matrix(reg, parent), transform);
    }

    placement_t placement(const ecs::registry_t& reg, ecs::entity_t entity, const transform_t& transform)
    { return placement_under(reg, transform_system::parent(reg, entity), transform); }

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

    JPH::RefConst<JPH::Shape> build_body_shape(const shape_t& shape, std::span<const part_t> parts)
    { return parts.empty() ? build_shape(shape) : build_parts(parts); }

    JPH::AABox bounds(state_t& state, JPH::BodyID id)
    { return state.system.GetBodyInterfaceNoLock().GetTransformedShape(id).GetWorldSpaceBounds(); }

    void wake(state_t& state, JPH::AABox box)
    {
        box.ExpandBy(JPH::Vec3::sReplicate(WAKE_MARGIN));
        state.system.GetBodyInterfaceNoLock().ActivateBodiesInAABox(box, {}, {});
    }

    void teleport(state_t& state, JPH::BodyID id, const pose_t& pose, JPH::EActivation activation)
    {
        JPH::AABox box = bounds(state, id);
        state.system.GetBodyInterfaceNoLock().SetPositionAndRotation(id, to_jolt(pose.position), to_jolt(pose.rotation),
                                                                     activation);
        box.Encapsulate(bounds(state, id));
        wake(state, box);
    }

    std::string name_of(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const tag_t* tag = reg.try_get<tag_t>(entity);
        return "'" + (tag ? tag->name : std::string{}) + "' (entity " + std::to_string(entt::to_integral(entity)) + ")";
    }

    // refused triangles, parts of other layers
    void report_shape(const ecs::registry_t& reg, ecs::entity_t entity, body_t& body, const shape_t& shape,
                      std::span<const part_t> parts, u32 layer)
    {
        const bool refused = parts.empty() ? shape.refused
                                           : std::any_of(parts.begin(), parts.end(),
                                                         [](const part_t& part) { return part.shape.refused; });
        const bool mixed =
            std::any_of(parts.begin(), parts.end(), [&](const part_t& part) { return part.layer != layer; });

        if (refused && !body.reported_refused)
        {
            const auto report = [&](ecs::entity_t collider)
            {
                TAU_LOG_ERROR("PHYSICS",
                              "{}: a dynamic body can't collide as triangles, it collides as nothing: import its "
                              "model with Collision Convex",
                              name_of(reg, collider));
            };
            if (parts.empty()) { report(entity); }
            for (const part_t& part : parts)
            {
                if (part.shape.refused) { report(part.entity); }
            }
        }
        if (mixed && !body.reported_mixed)
        {
            TAU_LOG_WARN("PHYSICS", "{}: its colliders name other layers, the body collides on its own ({})",
                         name_of(reg, entity), layer_name(layer));
        }
        body.reported_refused = refused;
        body.reported_mixed = mixed;
    }

    void create_body(state_t& state, ecs::registry_t& reg, ecs::entity_t entity, const rigidbody_t& rb,
                     const transform_t& transform, body_t& body, const placement_t& at, const shape_t& shape,
                     std::span<const part_t> parts, u32 layer, JPH::RefConst<JPH::Shape> built, bool sleeps)
    {
        JPH::BodyInterface& bodies = state.system.GetBodyInterface();
        const bool moving = rb.type != body_type_e::STATIC;
        body.reported_refused = body.reported_mixed = body.reported_locks = false;
        report_shape(reg, entity, body, shape, parts, layer);
        report_locks(reg, entity, body, rb);

        if (!built) { built = build_body_shape(shape, parts); }
        JPH::BodyCreationSettings settings(built, to_jolt(at.pose.position), to_jolt(at.pose.rotation),
                                           motion_type(rb.type), object_layer(layer, moving));
        settings.mIsSensor = rb.sensor;
        settings.mCollideKinematicVsNonDynamic = rb.sensor && rb.type == body_type_e::KINEMATIC;
        settings.mMotionQuality = motion_quality(rb);
        settings.mAllowSleeping = sleeps;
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
            settings.mAllowedDOFs = allowed_dofs(rb);
        }
        else if (rb.type == body_type_e::KINEMATIC && has_triangles(shape, parts))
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
        body.parts.assign(parts.begin(), parts.end());
        body.layer = layer;
        body.parent = dynamic ? parent_frame(reg, transform_system::parent(reg, entity)) : parent_frame_t{};
        body.position = dynamic ? transform.local_position : at.pose.position;
        body.rotation = dynamic ? transform.local_rotation : at.pose.rotation;
        body.was_active = moving;
        body.previous = body.current = local_pose(transform);

        // what it got before it existed; accelerations wait for the step
        if (body_input_t* in = reg.try_get<body_input_t>(entity))
        {
            if (dynamic)
            {
                const vec3 linear = in->set_linear ? in->linear_velocity : vec3{};
                const vec3 angular = in->set_angular ? in->angular_velocity : vec3{};
                bodies.SetLinearAndAngularVelocity(body.id, to_jolt(linear + in->velocity_change),
                                                   to_jolt(angular + in->angular_velocity_change));
                bodies.AddForceAndTorque(body.id, to_jolt(in->force), to_jolt(in->torque));
                bodies.AddImpulse(body.id, to_jolt(in->impulse));
                bodies.AddAngularImpulse(body.id, to_jolt(in->angular_impulse));
            }
            const vec3 acceleration = dynamic ? in->acceleration : vec3{};
            const vec3 angular_acceleration = dynamic ? in->angular_acceleration : vec3{};
            *in = {};
            in->acceleration = acceleration;
            in->angular_acceleration = angular_acceleration;
        }
    }

    void replace_shape(state_t& state, const rigidbody_t& rb, body_t& body, const shape_t& shape,
                       std::span<const part_t> parts, JPH::RefConst<JPH::Shape> built)
    {
        JPH::AABox box = bounds(state, body.id);
        if (!built) { built = build_body_shape(shape, parts); }
        // triangles have no mass of their own: a kinematic body keeps its last
        state.system.GetBodyInterface().SetShape(body.id, built, !has_triangles(shape, parts),
                                                 rb.type == body_type_e::STATIC ? JPH::EActivation::DontActivate
                                                                                : JPH::EActivation::Activate);
        body.shape = shape;
        body.parts.assign(parts.begin(), parts.end());
        box.Encapsulate(bounds(state, body.id));
        wake(state, box);

        // the new shape's own mass came with it: the rigidbody's again, its inertia scaled along
        if (rb.type == body_type_e::DYNAMIC)
        {
            const JPH::BodyLockWrite lock(state.system.GetBodyLockInterface(), body.id);
            if (lock.Succeeded()) { lock.GetBody().GetMotionProperties()->ScaleToMass(std::max(rb.mass, MIN_MASS)); }
        }
    }

    void note_change(state_t& state, u64 key, pair_t& pair)
    {
        if (pair.changed) { return; }
        pair.changed = true;
        pair.before = pair.touches;
        state.changed.push_back(key);
    }

    // the collider of the body's sub-shape: a part's, else the body's own
    ecs::entity_t collider_of(const ecs::registry_t& reg, ecs::entity_t owner, const JPH::Shape& shape,
                              const JPH::SubShapeID& sub_shape)
    {
        const body_t* body = owner != ecs::NULL_ENTITY ? reg.try_get<body_t>(owner) : nullptr;
        if (!body || body->parts.empty()) { return owner; }
        if (shape.GetType() == JPH::EShapeType::Compound)
        {
            const auto& compound = static_cast<const JPH::CompoundShape&>(shape);
            JPH::SubShapeID rest;
            const u32 part = compound.GetCompoundUserData(compound.GetSubShapeIndexFromID(sub_shape, rest));
            return part < body->parts.size() ? body->parts[part].entity : owner;
        }
        // one part built: its shape alone
        for (const part_t& part : body->parts)
        {
            if (part.shape.kind != shape_kind_e::EMPTY) { return part.entity; }
        }
        return owner;
    }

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
        world.registry.on_destroy<character_state_t>().connect<&on_character_destroyed>();
    }

    void destroy(world_t& world)
    {
        state_t* state = world_access_t::physics_state(world);
        if (!state) { return; }

        stop(world);
        world.registry.on_destroy<body_t>().disconnect<&on_body_destroyed>();
        world.registry.on_destroy<character_state_t>().disconnect<&on_character_destroyed>();
        world.registry.ctx().erase<state_t*>();
        world_access_t::physics_state(world) = nullptr;
        delete state;

        release_jolt();
    }

    void begin_play(world_t& world)
    {
        if (state_t* state = state_of(world)) { state->layer_pairs.collides = project_layers().collides; }
    }

    void begin_step(world_t& world)
    {
        state_t* state = state_of(world);
        if (!state) { return; }

        ecs::registry_t& reg = world.registry;
        const transform_system::links_view_t hierarchy = transform_system::links_view(reg);

        // the rigidbody, collider or transform went (removed, turned off); a collider alone that a rigidbody above
        // took in as a part
        std::vector<ecs::entity_t>& orphans = state->entities;
        orphans.clear();
        state->characters = !reg.storage<character_t>().empty() || !reg.storage<character_state_t>().empty();
        const bool characters = state->characters;
        for (const ecs::entity_t entity : reg.view<body_t>())
        {
            // made for what the entity is now: a rigidbody, a character (a rigidbody wins), a collider alone
            if (reg.all_of<rigidbody_t, transform_t>(entity))
            {
                if (characters && reg.all_of<character_state_t>(entity)) { orphans.push_back(entity); }
                continue;
            }
            const bool character = characters && reg.all_of<character_state_t>(entity);
            if (characters && reg.all_of<character_t, transform_t>(entity))
            {
                if (!character) { orphans.push_back(entity); }
                continue;
            }
            if (character || !reg.all_of<collider_t, transform_t>(entity) ||
                owner_of(reg, hierarchy, entity) != ecs::NULL_ENTITY)
            {
                orphans.push_back(entity);
            }
        }
        reg.remove<body_t>(orphans.begin(), orphans.end());
        reg.remove<body_input_t>(orphans.begin(), orphans.end());
        if (characters) { reg.remove<character_state_t>(orphans.begin(), orphans.end()); }
        reg.remove<shown_pose_t>(orphans.begin(), orphans.end());

        size_t own_colliders = 0;
        for (auto [entity, rb, transform] : reg.view<rigidbody_t, transform_t>().each())
        {
            own_colliders += refresh_body(*state, reg, hierarchy, entity, rb, transform) ? 1 : 0;
        }
        if (characters)
        {
            for (auto [entity, character, transform] :
                 reg.view<character_t, transform_t>(entt::exclude<rigidbody_t>).each())
            {
                own_colliders += refresh_character(*state, reg, hierarchy, entity, character, transform) ? 1 : 0;
            }
        }

        // a collider with no rigidbody or character at or above it is a static body, one below them a part
        state->implicit.clear();
        if (reg.storage<collider_t>().size() > own_colliders)
        {
            for (const ecs::entity_t entity : reg.view<collider_t, transform_t>(entt::exclude<rigidbody_t>))
            {
                if (owner_of(reg, hierarchy, entity) != ecs::NULL_ENTITY) { continue; }
                state->implicit.push_back(entity);
                refresh_body(*state, reg, hierarchy, entity, implicit_static(), reg.get<transform_t>(entity));
            }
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
        const transform_system::links_view_t hierarchy = transform_system::links_view(reg);

        for (auto [entity, rb, transform, body] : reg.view<rigidbody_t, transform_t, body_t>().each())
        {
            if (body.id.IsInvalid()) { continue; }

            if (rb.type == body_type_e::DYNAMIC)
            {
                // moved by someone else: its transform or one above it (moves physics made above it come after the
                // update)
                const parent_frame_t parent = parent_frame(reg, transform_system::links(hierarchy, entity).parent);
                const bool carried = !same(parent, body.parent);
                if (carried || !same(local_pose(transform), {body.position, body.rotation}))
                {
                    teleport(*state, body.id, placement(parent, transform).pose, JPH::EActivation::Activate);
                    body.position = transform.local_position;
                    body.rotation = transform.local_rotation;
                    const carry_t* jump = reg.try_get<carry_t>(entity);
                    body.previous = jump && parent.entity == ecs::NULL_ENTITY ? detail::carried(*jump, body.previous)
                                                                              : local_pose(transform);
                }
                if (carried) { body.parent = parent; }
                continue;
            }

            if (rb.type == body_type_e::STATIC)
            {
                follow(*state, reg, entity, transform, body);
                continue;
            }

            const pose_t pose = placement(reg, entity, transform).pose;
            if (!same(pose, {body.position, body.rotation}) || bodies.IsActive(body.id))
            {
                bodies.MoveKinematic(body.id, to_jolt(pose.position), to_jolt(pose.rotation), dt);
            }
            body.position = pose.position;
            body.rotation = pose.rotation;
        }
        // accelerations over this step; inputs of bodies that exist are spent
        if (!reg.storage<body_input_t>().empty())
        {
            std::vector<ecs::entity_t>& spent = state->entities;
            spent.clear();
            for (auto [entity, in, body] : reg.view<body_input_t, body_t>().each())
            {
                if (body.id.IsInvalid()) { continue; }
                if (bodies.GetMotionType(body.id) == JPH::EMotionType::Dynamic)
                {
                    bodies.AddLinearAndAngularVelocity(body.id, to_jolt(in.acceleration * dt),
                                                       to_jolt(in.angular_acceleration * dt));
                }
                spent.push_back(entity);
            }
            reg.remove<body_input_t>(spent.begin(), spent.end());
        }

        // colliders alone: the fixed stage may have taken their transform or body since
        for (const ecs::entity_t entity : state->implicit)
        {
            if (!reg.valid(entity) || reg.any_of<rigidbody_t, character_t>(entity)) { continue; }
            const auto [transform, body] = reg.try_get<transform_t, body_t>(entity);
            if (transform && body && !body->id.IsInvalid()) { follow(*state, reg, entity, *transform, *body); }
        }

        if (state->characters) { follow_characters(*state, reg, hierarchy); }

        // awake when the update starts: Jolt finds all their contacts in it
        {
            std::scoped_lock lock(state->activation_listener.mutex);
            state->awake.swap(state->activation_listener.activated);
        }
        state->awake.insert(state->awake.end(), state->woke.begin(), state->woke.end());
        state->woke.clear();

        // Jolt's rule: a collision step per 1/60 s or part of it (a slower fixed rate stays stable)
        const i32 collision_steps = std::max(1, static_cast<i32>(std::ceil(dt * 60.0f - 1e-3f)));
        state->system.Update(dt, collision_steps, &state->temp_allocator, &state->jobs);

        {
            std::scoped_lock lock(state->activation_listener.mutex);
            state->woke.swap(state->activation_listener.activated);
        }

        // where the step moved them (including bodies falling asleep), parented ones after the others
        for (auto [entity, rb, transform, body] : reg.view<rigidbody_t, transform_t, body_t>().each())
        {
            if (!body.id.IsInvalid() && rb.type == body_type_e::DYNAMIC)
            {
                if (body.parent.entity != ecs::NULL_ENTITY)
                {
                    state->by_depth.emplace_back(0, entity);
                    continue;
                }
                const bool active = bodies.IsActive(body.id);
                if (active || body.was_active)
                {
                    JPH::RVec3 position;
                    JPH::Quat rotation;
                    bodies.GetPositionAndRotation(body.id, position, rotation);
                    set_local_pose(transform, {from_jolt(position), from_jolt(rotation)});
                    body.position = transform.local_position;
                    body.rotation = transform.local_rotation;
                }
                body.was_active = active;
            }
            body.current = local_pose(transform);
        }
        if (!state->by_depth.empty()) { take_in_parented(*state, reg, hierarchy); }
        if (state->characters) { end_characters_step(reg); }
        reg.clear<carry_t>();

        update_contacts(world, *state);
    }

    void carry(world_t& world, ecs::entity_t entity, const mat4& by)
    {
        ecs::registry_t& reg = world.registry;
        if (!state_of(world) || !reg.valid(entity)) { return; }
        if (reg.all_of<body_t>(entity))
        {
            reg.emplace_or_replace<carry_t>(entity, translation_of(by), rotation_of(by));
        }
        for (ecs::entity_t c = transform_system::first_child(reg, entity); c != ecs::NULL_ENTITY;
             c = transform_system::next_sibling(reg, c))
        {
            carry(world, c, by);
        }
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
                !same(local_pose(transform), body.current))
            {
                if (body.shown) { snapped.push_back(entity); }
                body.shown = false;
                continue;
            }

            const pose_t shown = blend(body.previous, body.current, alpha);
            reg.emplace_or_replace<shown_pose_t>(entity, shown.position, shown.rotation);
            body.shown = true;
        }
        if (state->characters) { interpolate_characters(reg, alpha, snapped); }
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
        world.registry.clear<character_state_t>();
        world.registry.clear<body_t>();
        state->stopping = false;
        world.registry.clear<shown_pose_t>();
        world.registry.clear<body_input_t>();
        state->touches.clear();
        state->pairs.clear();
        state->sleeping.clear();
        state->removed.clear();
        state->woke.clear();
        state->implicit.clear();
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
    using detail::state_t;

    std::span<const contact_t> contacts(const world_t& world)
    {
        const state_t* state = detail::state_of(world);
        if (!state) { return {}; }
        return state->in_fixed_step ? state->step_contacts : state->frame_contacts;
    }

    std::optional<hit_t> raycast(world_t& world, const ray_t& query, f32 max_distance, const query_filter_t& filter)
    {
        const state_t* state = detail::state_of(world);
        const std::optional<JPH::RRayCast> ray = detail::jolt_ray(query, max_distance);
        if (!state || !ray) { return std::nullopt; }

        JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> collector;
        detail::cast_ray(world, *state, *ray, filter, collector);
        if (!collector.HadHit()) { return std::nullopt; }
        return detail::ray_hit(world, *state, *ray, collector.mHit, max_distance);
    }

    void raycast_all(world_t& world, const ray_t& query, f32 max_distance, std::vector<hit_t>& out,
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
            out.push_back(detail::ray_hit(world, *state, *ray, result, max_distance));
        }
    }

    std::optional<hit_t> cast(world_t& world, const query_shape_t& shape, const vec3& direction, f32 max_distance,
                              const query_filter_t& filter)
    {
        const state_t* state = detail::state_of(world);
        if (!state) { return std::nullopt; }

        JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> collector;
        if (!detail::cast_shape(world, *state, shape, direction, max_distance, filter, collector) ||
            !collector.HadHit())
        {
            return std::nullopt;
        }
        return detail::cast_hit(world, *state, collector.mHit, max_distance);
    }

    void cast_all(world_t& world, const query_shape_t& shape, const vec3& direction, f32 max_distance,
                  std::vector<hit_t>& out, const query_filter_t& filter)
    {
        out.clear();
        const state_t* state = detail::state_of(world);
        if (!state) { return; }

        JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
        if (!detail::cast_shape(world, *state, shape, direction, max_distance, filter, collector)) { return; }
        collector.Sort();
        for (const JPH::ShapeCastResult& result : collector.mHits)
        {
            const hit_t hit = detail::cast_hit(world, *state, result, max_distance);
            if (std::none_of(out.begin(), out.end(), [&](const hit_t& h) { return h.collider == hit.collider; }))
            {
                out.push_back(hit);
            }
        }
    }

    void overlap(world_t& world, const query_shape_t& shape, std::vector<overlap_t>& out, const query_filter_t& filter)
    {
        detail::with_query_shape(shape, [&](const JPH::Shape& built, JPH::RMat44Arg at)
                                 { detail::overlapping(world, built, at, out, filter); });
    }

    vec3 linear_velocity(entity_ref_t ref) { return detail::velocity(ref, false); }
    void set_linear_velocity(entity_ref_t ref, const vec3& velocity) { detail::set_velocity(ref, velocity, false); }
    vec3 angular_velocity(entity_ref_t ref) { return detail::velocity(ref, true); }
    void set_angular_velocity(entity_ref_t ref, const vec3& velocity) { detail::set_velocity(ref, velocity, true); }

    void add_force(entity_ref_t ref, const vec3& force, force_e mode) { detail::add(ref, force, mode, false); }
    void add_torque(entity_ref_t ref, const vec3& torque, force_e mode) { detail::add(ref, torque, mode, true); }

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
