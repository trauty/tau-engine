#pragma once

#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/defines.h"
#include "tau/guid.h"
#include "tau/scene.h"
#include "tau/systems/enabled.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <cassert>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tau
{
    struct entity_ref_t;

    struct destroy_desc_t
    {
        // the children move up to its parent in its place, keeping their world pose, instead of going along
        bool keep_children = false;
    };

    namespace entity
    {
        // the entities and everything below them, at the end of the running stage (outside a stage: when the next
        // frame starts), as one batch; until then they stay valid and readable
        TAU_ENGINE_API void destroy(world_t& world, std::span<const ecs::entity_t> entities,
                                    const destroy_desc_t& desc = {});
        // at once: a view being iterated that holds one of them breaks
        TAU_ENGINE_API void destroy_now(world_t& world, std::span<const ecs::entity_t> entities,
                                        const destroy_desc_t& desc = {});

        // the entities' own flags at the end of the running stage (outside a stage: when the next frame starts),
        // after its destroys; off, their components and everything below them go off
        TAU_ENGINE_API void set_enabled(world_t& world, std::span<const ecs::entity_t> entities, bool enabled);
        // at once: a view being iterated over one of their components breaks
        TAU_ENGINE_API void set_enabled_now(world_t& world, std::span<const ecs::entity_t> entities, bool enabled);
        // entities without a parent and everything below them into a loaded scene, or the persistent one (it stays
        // across single loads); a child stays with its root (warns)
        TAU_ENGINE_API void set_scene(world_t& world, std::span<const ecs::entity_t> entities, scene_id_t scene);

        // the entity and everything below it jumped where the game put it (a respawn): what is shown between fixed
        // steps and the renderer's histories start over there (the main view's when the active camera is among them)
        TAU_ENGINE_API void teleport(world_t& world, ecs::entity_t entity);
        // carried by a rigid transform after the game moved it (through a view link: view_link_through): what is
        // shown between fixed steps, motion vectors and the renderer's histories go on through it (the main view
        // rebased when the active camera is among them)
        TAU_ENGINE_API void teleport(world_t& world, ecs::entity_t entity, const mat4& carry);
    } // namespace entity

    // the children in sibling order; the next one is read before a child is handed out, so destroy_now on it is fine
    struct entity_children_t
    {
        struct iterator_t
        {
            world_t* world = nullptr;
            ecs::entity_t current = ecs::NULL_ENTITY;
            ecs::entity_t next = ecs::NULL_ENTITY;

            entity_ref_t operator*() const;
            iterator_t& operator++()
            {
                current = next;
                next = sibling_of(current);
                return *this;
            }
            bool operator==(const iterator_t& other) const { return current == other.current; }

            ecs::entity_t sibling_of(ecs::entity_t entity) const
            {
                return entity != ecs::NULL_ENTITY ? transform_system::next_sibling(world->registry, entity)
                                                  : ecs::NULL_ENTITY;
            }
        };

        world_t* world = nullptr;
        ecs::entity_t first = ecs::NULL_ENTITY;

        iterator_t begin() const
        {
            iterator_t it{world, first, ecs::NULL_ENTITY};
            it.next = it.sibling_of(first);
            return it;
        }
        iterator_t end() const { return {world, ecs::NULL_ENTITY, ecs::NULL_ENTITY}; }
    };

    // an entity of a world, for code that runs now; never stored in a component (it holds the world pointer):
    // components keep ecs::entity_t, which saves as a guid
    struct entity_ref_t
    {
        world_t* world = nullptr;
        ecs::entity_t id = ecs::NULL_ENTITY;

        bool valid() const { return world != nullptr && world->registry.valid(id); }
        explicit operator bool() const { return valid(); }
        bool operator==(const entity_ref_t& other) const { return world == other.world && id == other.id; }

        // has / get / try_get / add / remove reach a component whether it is on or off: one that is off keeps its
        // values and the writes to it for when it comes back. Views and the registry's own calls see only those on
        template <typename T>
        bool has() const
        { return valid() && enabled_system::contains<T>(world->registry, id); }

        template <typename T>
        T& get() const
        {
            T* component = enabled_system::find<T>(world->registry, id);
            assert(component && "entity_ref_t::get without the component");
            return *component;
        }

        template <typename T>
        T* try_get() const
        { return valid() ? enabled_system::find<T>(world->registry, id) : nullptr; }

        // replaces one already there in place, on or off (a transform keeps its place in the hierarchy); a new one
        // is off while the entity is off in the hierarchy
        template <typename T, typename... Args>
        decltype(auto) add(Args&&... args) const
        {
            if constexpr (std::is_empty_v<T>) { enabled_system::add<T>(world->registry, id); }
            else
            {
                T& component = enabled_system::add<T>(world->registry, id, std::forward<Args>(args)...);
                if constexpr (requires { component.on_added(); }) { component.on_added(); }
                return component;
            }
        }

        template <typename T>
        void remove() const
        {
            if (valid()) { enabled_system::remove<T>(world->registry, id); }
        }

        // its own flag, as applied; false when invalid
        bool enabled() const { return valid() && enabled_system::enabled(world->registry, id); }
        // it and every entity above it on, as applied
        bool enabled_in_hierarchy() const
        { return valid() && enabled_system::enabled_in_hierarchy(world->registry, id); }

        // off, its components and everything below it go off (views skip them, a light or renderer leaves the
        // frame, a rigidbody its body); on, each comes back to its own flag. Components without reflection stay on.
        // At the end of the running stage (outside a stage: when the next frame starts), after its destroys
        void set_enabled(bool enabled) const
        {
            if (world) { entity::set_enabled(*world, {&id, 1}, enabled); }
        }
        // at once: a view being iterated over one of its components breaks
        void set_enabled_now(bool enabled) const
        {
            if (world) { entity::set_enabled_now(*world, {&id, 1}, enabled); }
        }

        // the component's own flag, as applied; false without one
        template <typename T>
        bool enabled() const
        { return valid() && enabled_system::enabled<T>(world->registry, id); }

        // one component on or off, at the end of the running stage like set_enabled; only reflected components
        // switch, tag and transform never
        template <typename T>
        void set_enabled(bool enabled) const
        {
            if constexpr (enabled_system::always_enabled<T>) { set_enabled_now<T>(enabled); }
            else if (world) { enabled_system::request(*world, {&id, 1}, enabled_system::type_hash<T>(), enabled); }
        }
        // at once: a view being iterated over T breaks
        template <typename T>
        void set_enabled_now(bool enabled) const
        {
            if (valid()) { enabled_system::set_enabled_now<T>(world->registry, id, enabled); }
        }

        // it and everything below it, at the end of the running stage (outside a stage: when the next frame
        // starts); valid until then. A plain reg.destroy moves the children up instead (Debug warns)
        void destroy(const destroy_desc_t& desc = {}) const
        {
            if (world) { entity::destroy(*world, {&id, 1}, desc); }
        }
        // at once: a view being iterated that holds it or one below it breaks
        void destroy_now(const destroy_desc_t& desc = {}) const
        {
            if (world) { entity::destroy_now(*world, {&id, 1}, desc); }
        }

        // its root's scene; NONE when invalid
        scene_id_t scene() const { return world ? scene::of(*world, id) : scene_id_t::NONE; }
        // it (without a parent) and everything below it into a loaded scene, or scene_id_t::PERSISTENT: it then
        // stays across single loads; a child stays with its root (warns)
        void set_scene(scene_id_t scene) const
        {
            if (world) { entity::set_scene(*world, {&id, 1}, scene); }
        }

        const std::string& name() const
        {
            static const std::string none;
            const tag_t* tag = try_get<tag_t>();
            return tag ? tag->name : none;
        }

        void set_name(std::string_view name) const { add<tag_t>(std::string(name)); }

        // 0 without one
        u64 guid() const { return valid() ? guid_system::of(world->registry, id) : 0; }

        entity_ref_t parent() const
        { return {world, valid() ? transform_system::parent(world->registry, id) : ecs::NULL_ENTITY}; }

        // an invalid parent makes it a root
        void set_parent(entity_ref_t new_parent, bool keep_world = false) const
        {
            const ecs::entity_t parent_id = new_parent.valid() ? new_parent.id : ecs::NULL_ENTITY;
            if (keep_world) { transform_system::set_parent_keep_world(world->registry, id, parent_id); }
            else
            {
                transform_system::set_parent(world->registry, id, parent_id);
            }
        }

        entity_children_t children() const
        { return {world, valid() ? transform_system::first_child(world->registry, id) : ecs::NULL_ENTITY}; }

        // the locals (needs a transform_t)
        transform_t& transform() const { return get<transform_t>(); }

        // the true pose, composed from the locals now: sees this stage's writes; the identity without a transform
        mat4 world_matrix() const { return transform_system::world_matrix(world->registry, id); }
        vec3 world_position() const { return transform_system::world_position(world->registry, id); }
        quat world_rotation() const { return transform_system::world_rotation(world->registry, id); }
        vec3 world_scale() const { return transform_system::world_scale(world->registry, id); }

        // the locals change so the true pose becomes this (needs a transform_t)
        void set_world_position(vec3 position) const
        { transform_system::set_world_position(world->registry, id, position); }
        void set_world_rotation(quat rotation) const
        { transform_system::set_world_rotation(world->registry, id, rotation); }
        void set_world_pose(vec3 position, quat rotation) const
        { transform_system::set_world_pose(world->registry, id, position, rotation); }

        // the shown pose, what the frame draws: as of the last transform update, interpolated bodies; for visuals
        mat4 shown_world_matrix() const { return transform_system::shown_world_matrix(world->registry, id); }
        vec3 shown_world_position() const { return transform_system::shown_world_position(world->registry, id); }
        quat shown_world_rotation() const { return transform_system::shown_world_rotation(world->registry, id); }

        // a stored id of the same world
        entity_ref_t other(ecs::entity_t entity) const { return {world, entity}; }
    };

    inline entity_ref_t entity_children_t::iterator_t::operator*() const { return {world, current}; }

    namespace entity
    {
        // with a guid (0: a new one), a tag_t and a transform_t
        inline entity_ref_t create(world_t& world, std::string_view name = "Entity", u64 guid = 0)
        {
            const ecs::entity_t id = world.registry.create();
            guid_system::assign(world.registry, id, guid != 0 ? guid : guid::generate());
            world.registry.emplace<tag_t>(id, std::string(name));
            world.registry.emplace<transform_t>(id);
            return {&world, id};
        }

        inline entity_ref_t find(world_t& world, u64 guid) { return {&world, guid_system::find(world.registry, guid)}; }

        // T's components that do not run, for code that turns them back on (registry.view<T>() sees only those that
        // run). disabled: turned off themselves (enabled<T>() false); inactive: on themselves, below an off entity
        // (the off entities: registry.view<disabled_t>()). set_enabled while iterating is fine, a _now call breaks it
        template <typename T>
        auto view_disabled(world_t& world)
        {
            static_assert(!enabled_system::always_enabled<T>, "this component never turns off");
            return entt::basic_view{enabled_system::pool<T>(world.registry, enabled_system::state_e::OFF)};
        }

        template <typename T>
        auto view_inactive(world_t& world)
        {
            static_assert(!enabled_system::always_enabled<T>, "this component never turns off");
            return entt::basic_view{enabled_system::pool<T>(world.registry, enabled_system::state_e::INACTIVE)};
        }
    } // namespace entity
} // namespace tau
