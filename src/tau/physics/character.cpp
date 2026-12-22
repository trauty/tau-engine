#include "tau/log.h"
#include "tau/physics/physics.h"
#include "tau/physics/state.h"
#include "tau/world.h"

#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeFilter.h>
#include <algorithm>
#include <cmath>

namespace tau::physics::detail
{
    namespace
    {
        // its contacts this close touch it: twice the gap Jolt keeps
        constexpr f32 TOUCH_DISTANCE = 0.04f;
        // passes over its contacts taking their part out of the velocity (corners)
        constexpr u32 SLIDE_PASSES = 4;
        // a move this long wakes what sleeps around its path (a box resting on it), shorter ones don't
        constexpr f32 WAKE_SHIFT = 1.0e-3f;
        // the rays for the ground's face: beside the touch, from above it to below
        constexpr f32 FACE_SHIFT = 2.0e-3f;
        constexpr f32 FACE_REACH = 0.1f;
        // touched this straight (0.1 degrees): flat ground
        constexpr f32 FACE_STRAIGHT = 0.999998f;

        // kinematic, placed by its moves
        rigidbody_t inner_body(const character_t& character)
        {
            rigidbody_t rb;
            rb.type = body_type_e::KINEMATIC;
            rb.mass = std::max(character.mass, MIN_MASS);
            rb.interpolate = false;
            return rb;
        }

        bool same_settings(const character_t& a, const character_t& b)
        {
            return same(a.max_slope, b.max_slope) && same(a.step_height, b.step_height) &&
                   same(a.floor_snap, b.floor_snap) && same(a.mass, b.mass) && same(a.strength, b.strength);
        }

        void apply_settings(JPH::CharacterVirtual& character, const character_t& settings)
        {
            character.SetMaxSlopeAngle(radians(std::clamp(settings.max_slope, 0.0f, 90.0f)));
            character.SetMass(std::max(settings.mass, 0.0f));
            character.SetMaxStrength(std::max(settings.strength, 0.0f));
        }

        vec3 up_of(const quat& rotation) { return normalize(rotate(rotation, {0.0f, 1.0f, 0.0f})); }

        // its moves collide on its layer and never with its inner body
        struct move_filters_t
        {
            JPH::DefaultBroadPhaseLayerFilter broad_phase;
            JPH::DefaultObjectLayerFilter layers;
            JPH::IgnoreSingleBodyFilter bodies;
            JPH::ShapeFilter shapes;

            move_filters_t(const state_t& state, u32 layer, const JPH::BodyID& inner)
                : broad_phase(state.system.GetDefaultBroadPhaseLayerFilter(object_layer(layer, true))),
                  layers(state.system.GetDefaultLayerFilter(object_layer(layer, true))), bodies(inner)
            {
            }
        };

        // its own collider, else its first part's; contacts name it for the character's side
        ecs::entity_t own_collider(const ecs::registry_t& reg, ecs::entity_t entity, const body_t& body)
        {
            if (reg.all_of<collider_t>(entity)) { return entity; }
            for (const part_t& part : body.parts)
            {
                if (part.shape.kind != shape_kind_e::EMPTY) { return part.entity; }
            }
            return entity;
        }

        // a write on it or above it since its last move teleports it; its rotation (and up) is always the transform's
        void place(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                   ecs::entity_t entity, const transform_t& transform, body_t& body, character_state_t& cs)
        {
            const parent_frame_t parent = parent_frame(reg, transform_system::links(hierarchy, entity).parent);
            const bool moved = !same(parent, cs.parent) || !same(transform.local_position, cs.local);
            const pose_t pose = placement(parent, transform).pose;
            const bool turned = !same(pose.rotation, cs.rotation);

            if (turned)
            {
                cs.character->SetRotation(to_jolt(pose.rotation));
                cs.character->SetUp(to_jolt(up_of(pose.rotation)));
            }
            if (moved)
            {
                cs.character->SetPosition(to_jolt(pose.position));
                teleport(state, body.id, pose, JPH::EActivation::DontActivate);
                // its contacts and ground where it is now: a teleport off a wall keeps nothing of that wall (its next
                // move would lose what goes into the old wall's normal)
                const move_filters_t filters(state, body.layer, body.id);
                cs.character->RefreshContacts(filters.broad_phase, filters.layers, filters.bodies, filters.shapes,
                                              state.temp_allocator);
                cs.ground_stale = true;
                // carried after its move (entity::teleport): the step's start goes along
                const carry_t* jump = reg.try_get<carry_t>(entity);
                body.previous =
                    jump && parent.entity == ecs::NULL_ENTITY ? carried(*jump, body.previous) : local_pose(transform);
            }
            else if (turned)
            {
                state.system.GetBodyInterfaceNoLock().SetRotation(body.id, to_jolt(pose.rotation),
                                                                  JPH::EActivation::DontActivate);
            }
            cs.parent = parent;
            cs.local = transform.local_position;
            cs.rotation = pose.rotation;
        }

        void touch(state_t& state, u64 key, const pair_t& first)
        {
            pair_t& pair = state.pairs[key];
            note_change(state, key, pair);
            if (pair.touches++ == 0)
            {
                pair.a = first.a;
                pair.b = first.b;
                pair.collider_a = first.collider_a;
                pair.collider_b = first.collider_b;
                pair.point = first.point;
                pair.normal = first.normal;
                pair.speed = first.speed;
            }
            else if (pair.before == 0) { pair.speed = std::max(pair.speed, first.speed); }
        }

        void untouch(state_t& state, u64 key)
        {
            const auto it = state.pairs.find(key);
            if (it == state.pairs.end() || it->second.touches == 0) { return; }
            note_change(state, key, it->second);
            it->second.touches--;
        }

        bool by_body(const character_touch_t& a, const character_touch_t& b)
        {
            const u32 x = a.body.GetIndexAndSequenceNumber();
            const u32 y = b.body.GetIndexAndSequenceNumber();
            return x != y ? x < y : a.sub_shape.GetValue() < b.sub_shape.GetValue();
        }

        bool same_touch(const character_touch_t& a, const character_touch_t& b)
        { return a.body == b.body && a.sub_shape == b.sub_shape; }

        // a contact its move left it touching: solid, not discarded, within the touch distance
        bool touching(const JPH::CharacterContact& c)
        {
            if (c.mIsSensorB || c.mWasDiscarded || c.mBodyB.IsInvalid()) { return false; }
            return c.mHadCollision || c.mDistance <= TOUCH_DISTANCE;
        }

        // what its move (by velocity) left it touching (solid bodies, sensors through its inner body) against what it
        // touched
        void update_touches(world_t& world, state_t& state, ecs::entity_t entity, const body_t& body,
                            const vec3& velocity, character_state_t& cs)
        {
            const JPH::CharacterVirtual::ContactList& contacts = cs.character->GetActiveContacts();
            std::vector<character_touch_t>& now = state.touching;
            now.clear();
            for (u32 i = 0; i < contacts.size(); i++)
            {
                const JPH::CharacterContact& c = contacts[i];
                if (!touching(c)) { continue; }
                // the pair slot holds the contact's index until the key is known
                now.push_back({c.mBodyB, c.mSubShapeIDB, i});
            }
            std::sort(now.begin(), now.end(), by_body);
            now.erase(std::unique(now.begin(), now.end(), same_touch), now.end());

            // now's entries take their pair keys: kept ones the old key, new ones a touch
            const JPH::BodyInterface& bodies = state.system.GetBodyInterfaceNoLock();
            size_t old = 0;
            for (character_touch_t& next : now)
            {
                for (; old < cs.touches.size() && by_body(cs.touches[old], next); old++)
                {
                    untouch(state, cs.touches[old].pair);
                }
                if (old < cs.touches.size() && same_touch(cs.touches[old], next))
                {
                    next.pair = cs.touches[old++].pair;
                    continue;
                }

                const JPH::CharacterContact& c = contacts[static_cast<u32>(next.pair)];
                next.pair = 0;
                const ecs::entity_t other = entity_of(c.mUserData);
                if (other == ecs::NULL_ENTITY) { continue; }
                const JPH::RefConst<JPH::Shape> shape = bodies.GetShape(c.mBodyB);
                pair_t first;
                first.a = entity;
                first.b = other;
                first.collider_a = own_collider(world.registry, entity, body);
                first.collider_b = shape ? collider_of(world.registry, other, *shape, c.mSubShapeIDB) : other;
                first.point = from_jolt(c.mPosition);
                // from the character towards the other
                first.normal = -from_jolt(c.mContactNormal);
                first.speed = std::max(dot(velocity - from_jolt(c.mLinearVelocity), first.normal), 0.0f);
                next.pair = pair_key(entity, other);
                touch(state, next.pair, first);
            }
            for (; old < cs.touches.size(); old++) { untouch(state, cs.touches[old].pair); }
            std::erase_if(now, [](const character_touch_t& t) { return t.pair == 0; });
            // the scratch and its list trade buffers: no allocation once warm
            cs.touches.swap(now);
        }

        // the move's result touches: per body and sub-shape the nearest contact, by body
        void collect_moved(world_t& world, state_t& state, character_state_t& cs)
        {
            const JPH::CharacterVirtual::ContactList& contacts = cs.character->GetActiveContacts();
            std::vector<u32>& order = state.touch_order;
            order.clear();
            for (u32 i = 0; i < contacts.size(); i++)
            {
                if (touching(contacts[i])) { order.push_back(i); }
            }
            std::sort(order.begin(), order.end(),
                      [&](u32 x, u32 y)
                      {
                          const JPH::CharacterContact& a = contacts[x];
                          const JPH::CharacterContact& b = contacts[y];
                          const u32 body_a = a.mBodyB.GetIndexAndSequenceNumber();
                          const u32 body_b = b.mBodyB.GetIndexAndSequenceNumber();
                          if (body_a != body_b) { return body_a < body_b; }
                          if (a.mSubShapeIDB != b.mSubShapeIDB)
                          {
                              return a.mSubShapeIDB.GetValue() < b.mSubShapeIDB.GetValue();
                          }
                          if (a.mDistance != b.mDistance) { return a.mDistance < b.mDistance; }
                          return x < y;
                      });

            std::vector<touch_t>& out = cs.moved;
            out.clear();
            const JPH::BodyInterface& bodies = state.system.GetBodyInterfaceNoLock();
            const JPH::CharacterContact* last = nullptr;
            for (const u32 i : order)
            {
                const JPH::CharacterContact& c = contacts[i];
                if (last && last->mBodyB == c.mBodyB && last->mSubShapeIDB == c.mSubShapeIDB) { continue; }
                last = &c;
                const ecs::entity_t other = entity_of(c.mUserData);
                if (other == ecs::NULL_ENTITY) { continue; }
                const JPH::RefConst<JPH::Shape> shape = bodies.GetShape(c.mBodyB);
                touch_t touch;
                touch.body = {&world, other};
                touch.collider = {&world, shape ? collider_of(world.registry, other, *shape, c.mSubShapeIDB) : other};
                touch.point = from_jolt(c.mPosition);
                touch.normal = from_jolt(c.mContactNormal);
                touch.velocity = from_jolt(c.mLinearVelocity);
                out.push_back(touch);
            }
        }

        // the moved velocity without its part into what it hit, relative to each contact's own motion: walls take
        // what goes into them, walkable ground the fall, steep slopes the climb (it slides down them)
        vec3 slide(const JPH::CharacterVirtual& character, vec3 v, const vec3& up)
        {
            for (u32 pass = 0; pass < SLIDE_PASSES; pass++)
            {
                bool changed = false;
                for (const JPH::CharacterContact& c : character.GetActiveContacts())
                {
                    if (!c.mHadCollision || c.mIsSensorB || c.mWasDiscarded) { continue; }
                    const vec3 normal = from_jolt(c.mContactNormal);
                    const vec3 relative = v - from_jolt(c.mLinearVelocity);
                    const f32 rise = dot(normal, up);
                    if (rise > 0.0f && !character.IsSlopeTooSteep(c.mSurfaceNormal))
                    {
                        const f32 fall = dot(relative, up);
                        if (fall < 0.0f)
                        {
                            v -= up * fall;
                            changed = true;
                        }
                        continue;
                    }
                    if (rise > 1.0e-3f)
                    {
                        const vec3 wall = normalize(normal - up * rise);
                        const f32 into = dot(v, wall) - dot(from_jolt(c.mLinearVelocity), wall);
                        if (into < 0.0f)
                        {
                            v -= wall * into;
                            changed = true;
                        }
                    }
                    const f32 into = dot(v - from_jolt(c.mLinearVelocity), normal);
                    if (into < 0.0f)
                    {
                        v -= normal * into;
                        changed = true;
                    }
                }
                if (!changed) { break; }
            }
            return v;
        }

        // the ground's face by rays: over an edge the contact's normal leans, and Jolt's surface normal is the
        // contact's wherever that points further up
        JPH::Vec3 surface_normal(const JPH::CharacterVirtual& character, const JPH::Body& body)
        {
            const JPH::Vec3 up = character.GetUp();
            const JPH::Vec3 point = character.GetGroundPosition();
            JPH::Vec3 touch = character.GetGroundNormal();
            JPH::Vec3 face = touch;
            for (const JPH::CharacterContact& c : character.GetActiveContacts())
            {
                if (c.mBodyB != body.GetID() || c.mPosition != point) { continue; }
                touch = c.mContactNormal;
                face = c.mSurfaceNormal;
                break;
            }
            const f32 rise = touch.Dot(up);
            if (rise > FACE_STRAIGHT) { return touch; }

            const JPH::Vec3 lean = touch - rise * up;
            const JPH::Vec3 side = FACE_SHIFT * lean.NormalizedOr(JPH::Vec3::sZero());
            const JPH::TransformedShape shape = body.GetTransformedShape();
            f32 best = -1.0f;
            // inside the edge it leans over; that face steeper than the touch: a ridge's other side, then past a
            // convex shape's rounding
            for (const JPH::Vec3& shift : {-side, side, -JPH::cDefaultConvexRadius * lean})
            {
                const JPH::RRayCast ray(point + shift + FACE_REACH * up, -2.0f * FACE_REACH * up);
                JPH::RayCastResult hit;
                if (!shape.CastRay(ray, hit)) { continue; }
                JPH::Vec3 n = shape.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, ray.GetPointOnRay(hit.mFraction));
                // a triangle's back
                if (n.Dot(up) < 0.0f) { n = -n; }
                if (n.Dot(up) > best)
                {
                    best = n.Dot(up);
                    face = n;
                }
                if (best > rise - 1.0e-3f) { break; }
            }
            return face;
        }

        ground_t ground_of(world_t& world, state_t& state, const JPH::CharacterVirtual& character)
        {
            ground_t ground;
            switch (character.GetGroundState())
            {
            case JPH::CharacterBase::EGroundState::OnGround: ground.state = ground_e::WALKABLE; break;
            case JPH::CharacterBase::EGroundState::OnSteepGround: ground.state = ground_e::STEEP; break;
            case JPH::CharacterBase::EGroundState::NotSupported: ground.state = ground_e::UNSUPPORTED; break;
            case JPH::CharacterBase::EGroundState::InAir: return ground;
            }

            const ecs::entity_t owner = entity_of(character.GetGroundUserData());
            ground.body = {&world, owner};
            ground.collider = {&world, owner};
            ground.point = from_jolt(character.GetGroundPosition());
            ground.contact_normal = from_jolt(character.GetGroundNormal());
            ground.surface_normal = ground.contact_normal;
            const JPH::BodyLockRead lock(state.system.GetBodyLockInterface(), character.GetGroundBodyID());
            if (lock.Succeeded())
            {
                const JPH::Body& body = lock.GetBody();
                ground.collider.id =
                    collider_of(world.registry, owner, *body.GetShape(), character.GetGroundSubShapeID());
                ground.surface_normal = from_jolt(surface_normal(character, body));
            }
            ground.velocity = from_jolt(character.GetGroundVelocity());
            return ground;
        }
    } // namespace

    bool refresh_character(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                           ecs::entity_t entity, const character_t& character, const transform_t& transform)
    {
        body_t& body = reg.get_or_emplace<body_t>(entity);
        character_state_t& cs = reg.get_or_emplace<character_state_t>(entity);
        const transform_system::links_t links = transform_system::links(hierarchy, entity);
        const placement_t at = placement_under(reg, links.parent, transform);

        // triangles refused as on a dynamic body: Jolt sweeps the character's shape
        const collider_t* own = reg.try_get<collider_t>(entity);
        std::vector<part_t>& parts = state.parts;
        parts_of(reg, entity, links.first_child, at.scale, body_type_e::DYNAMIC, parts);
        const shape_t shape = parts.empty()
                                  ? shape_of(own ? own : &character_capsule(), !own && collider_off(reg, entity),
                                             at.scale, body_type_e::DYNAMIC)
                                  : shape_t{};
        const u32 layer = own ? own->layer : parts.empty() ? 0 : parts.front().layer;
        const rigidbody_t rb = inner_body(character);

        if (!cs.character)
        {
            if (!body.id.IsInvalid())
            {
                TAU_LOG_ERROR("PHYSICS", "{}: a character on an entity that has a body already", name_of(reg, entity));
                return own != nullptr;
            }
            const JPH::RefConst<JPH::Shape> built = build_body_shape(shape, parts);
            JPH::CharacterVirtualSettings settings;
            settings.mShape = built;
            settings.mUp = to_jolt(up_of(at.pose.rotation));
            cs.character = new JPH::CharacterVirtual(&settings, to_jolt(at.pose.position), to_jolt(at.pose.rotation),
                                                     user_data(entity), &state.system);
            apply_settings(*cs.character, character);
            cs.settings = character;
            cs.local = transform.local_position;
            cs.rotation = at.pose.rotation;
            cs.parent = parent_frame(reg, links.parent);
            cs.ground = {};

            // its inner body never sleeps: sensors keep seeing it
            create_body(state, reg, entity, rb, transform, body, at, shape, parts, layer, built, false);
            body.previous = body.current = local_pose(transform);
            return own != nullptr;
        }

        if (body.id.IsInvalid()) { return own != nullptr; }
        if (!same_settings(cs.settings, character))
        {
            apply_settings(*cs.character, character);
            cs.settings = character;
        }
        if (!same_shape(body.shape, shape) || !same_parts(body.parts, parts))
        {
            // refused while the new shape would be stuck (standing up under a ceiling): tried again next step
            const JPH::RefConst<JPH::Shape> built = build_body_shape(shape, parts);
            const move_filters_t filters(state, body.layer, body.id);
            if (cs.character->SetShape(built, 1.5f * state.system.GetPhysicsSettings().mPenetrationSlop,
                                       filters.broad_phase, filters.layers, filters.bodies, filters.shapes,
                                       state.temp_allocator))
            {
                report_shape(reg, entity, body, shape, parts, layer);
                replace_shape(state, rb, body, shape, parts, built);
            }
        }
        if (layer != body.layer)
        {
            state.system.GetBodyInterface().SetObjectLayer(body.id, object_layer(layer, true));
            body.layer = layer;
        }
        body.previous = local_pose(transform);
        return own != nullptr;
    }

    void follow_characters(state_t& state, ecs::registry_t& reg, const transform_system::links_view_t& hierarchy)
    {
        for (auto [entity, character, transform, body, cs] :
             reg.view<character_t, transform_t, body_t, character_state_t>(entt::exclude<rigidbody_t>).each())
        {
            if (cs.character && !body.id.IsInvalid()) { place(state, reg, hierarchy, entity, transform, body, cs); }
        }
    }

    void end_characters_step(ecs::registry_t& reg)
    {
        for (auto [entity, character, transform, body] :
             reg.view<character_t, transform_t, body_t>(entt::exclude<rigidbody_t>).each())
        {
            body.current = local_pose(transform);
        }
    }

    void interpolate_characters(ecs::registry_t& reg, f32 alpha, std::vector<ecs::entity_t>& snapped)
    {
        for (auto [entity, character, transform, body] :
             reg.view<character_t, transform_t, body_t>(entt::exclude<rigidbody_t>).each())
        {
            // its position only: its rotation is the game's, shown as it is
            if (!character.interpolate || body.id.IsInvalid() || !same(transform.local_position, body.current.position))
            {
                if (body.shown) { snapped.push_back(entity); }
                body.shown = false;
                continue;
            }
            const vec3 position = lerp(body.previous.position, body.current.position, alpha);
            reg.emplace_or_replace<shown_pose_t>(entity, position, transform.local_rotation);
            body.shown = true;
        }
    }

    void drop_character_touches(state_t& state, ecs::registry_t& reg, std::span<const JPH::BodyID> removed)
    {
        for (auto [entity, cs] : reg.view<character_state_t>().each())
        {
            std::erase_if(cs.touches,
                          [&](const character_touch_t& t)
                          {
                              if (std::find(removed.begin(), removed.end(), t.body) == removed.end()) { return false; }
                              untouch(state, t.pair);
                              return true;
                          });
        }
    }

    void on_character_destroyed(ecs::registry_t& reg, ecs::entity_t entity)
    {
        character_state_t& cs = reg.get<character_state_t>(entity);
        state_t* const* state = reg.ctx().find<state_t*>();
        if (state && *state && !(*state)->stopping)
        {
            for (const character_touch_t& t : cs.touches) { untouch(**state, t.pair); }
        }
        cs.touches.clear();
        cs.character = nullptr;
    }
} // namespace tau::physics::detail

namespace tau::physics
{
    using detail::body_t;
    using detail::character_state_t;
    using detail::state_t;

    character_move_t move_character(entity_ref_t ref, const vec3& velocity)
    {
        character_move_t result;
        result.velocity = velocity;
        if (!ref.world) { return result; }
        world_t& world = *ref.world;
        state_t* state = detail::state_of(world);
        ecs::registry_t& reg = world.registry;
        const ecs::entity_t entity = ref.id;
        if (!state || !reg.valid(entity) || !reg.all_of<character_t, transform_t>(entity) ||
            reg.all_of<rigidbody_t>(entity))
        {
            return result;
        }
        if (!state->in_fixed_step)
        {
            if (!state->warned_move)
            {
                TAU_LOG_ERROR("PHYSICS", "move_character outside the fixed stage: nothing moves");
                state->warned_move = true;
            }
            return result;
        }

        const transform_system::links_view_t hierarchy = transform_system::links_view(reg);
        transform_t& transform = reg.get<transform_t>(entity);
        // added during this step: made now, not at the next
        if (!reg.all_of<character_state_t>(entity) || !reg.get<character_state_t>(entity).character)
        {
            state->characters = true;
            reg.remove<body_t>(entity);
            detail::refresh_character(*state, reg, hierarchy, entity, reg.get<character_t>(entity), transform);
        }
        body_t& body = reg.get<body_t>(entity);
        character_state_t& cs = reg.get<character_state_t>(entity);
        if (body.id.IsInvalid()) { return result; }
        detail::place(*state, reg, hierarchy, entity, transform, body, cs);

        JPH::CharacterVirtual& character = *cs.character;
        const character_t& settings = reg.get<character_t>(entity);
        const vec3 up = detail::up_of(cs.rotation);

        // while it stands it rides its ground: the step since its last move may have changed the ground's motion
        character.UpdateGroundVelocity();
        const vec3 carried = character.IsSupported() ? detail::from_jolt(character.GetGroundVelocity()) : vec3{};
        vec3 moved = velocity + carried;
        // on walkable ground it doesn't sink: a fall into it would slide it down the slope
        if (character.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround)
        {
            const f32 fall = dot(velocity, up);
            if (fall < 0.0f) { moved -= up * fall; }
        }
        const vec3 from = detail::from_jolt(character.GetPosition());
        character.SetLinearVelocity(detail::to_jolt(moved));

        JPH::CharacterVirtual::ExtendedUpdateSettings update;
        update.mStickToFloorStepDown = detail::to_jolt(up * -std::max(settings.floor_snap, 0.0f));
        update.mWalkStairsStepUp = detail::to_jolt(up * std::max(settings.step_height, 0.0f));
        const detail::move_filters_t filters(*state, body.layer, body.id);
        character.ExtendedUpdate(static_cast<f32>(world.fixed_dt()), state->system.GetGravity(), update,
                                 filters.broad_phase, filters.layers, filters.bodies, filters.shapes,
                                 state->temp_allocator);

        // the transform at once: later systems see it
        const vec3 position = detail::from_jolt(character.GetPosition());
        transform.local_position =
            cs.parent.entity != ecs::NULL_ENTITY ? transform_point(inverse(cs.parent.world), position) : position;
        cs.local = transform.local_position;
        if (length(position - from) > detail::WAKE_SHIFT)
        {
            detail::teleport(*state, body.id, {position, cs.rotation}, JPH::EActivation::DontActivate);
        }
        else
        {
            state->system.GetBodyInterfaceNoLock().SetPosition(body.id, character.GetPosition(),
                                                               JPH::EActivation::DontActivate);
        }

        cs.ground = detail::ground_of(world, *state, character);
        cs.ground_stale = false;
        const vec3 ground = character.IsSupported() ? cs.ground.velocity : vec3{};
        result.velocity = detail::slide(character, moved, up) - ground;
        result.ground = cs.ground;
        detail::update_touches(world, *state, entity, body, moved, cs);
        detail::collect_moved(world, *state, cs);
        result.touches = cs.moved;
        return result;
    }

    ground_t character_ground(entity_ref_t ref)
    {
        if (!ref.world || !detail::state_of(*ref.world) || !ref.world->registry.valid(ref.id)) { return {}; }
        character_state_t* cs = ref.world->registry.try_get<character_state_t>(ref.id);
        if (!cs) { return {}; }
        if (cs->ground_stale && cs->character)
        {
            cs->ground = detail::ground_of(*ref.world, *detail::state_of(*ref.world), *cs->character);
            cs->ground_stale = false;
        }
        return cs->ground;
    }
} // namespace tau::physics
