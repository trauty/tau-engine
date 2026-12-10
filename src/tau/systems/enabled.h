#pragma once

#include "tau/components/enabled.h"
#include "tau/defines.h"
#include "tau/ecs.h"

#include <span>
#include <type_traits>
#include <utility>

namespace tau { struct world_t; }

// turned off entities and components: a component that is off sits in a second pool of its type, so no view sees it
// and its pool's construct / destroy hooks run as it goes off and on. Only reflected components switch; tag,
// transform and types with ALWAYS_ENABLED stay where they are
namespace tau::enabled_system
{
    // where an entity's component is
    enum class state_e : u8_t
    {
        NONE,
        // running: the type's own pool
        ON,
        // turned off itself
        OFF,
        // on itself, its entity off in the hierarchy
        INACTIVE,
    };

    // ON: the type's own pool, OFF / INACTIVE: named pools beside it
    constexpr u32_t pool_id(u32_t type_hash, state_e state)
    {
        if (state != state_e::OFF && state != state_e::INACTIVE) { return type_hash; }
        u32_t x = type_hash ^ (state == state_e::OFF ? 0x9e3779b9u : 0x85ebca6bu);
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    template <typename T>
    constexpr bool always_enabled = requires { requires T::ALWAYS_ENABLED; };

    template <typename T>
    u32_t type_hash()
    { return static_cast<u32_t>(entt::type_hash<T>::value()); }

    template <typename T>
    auto& pool(ecs::registry_t& reg, state_e state)
    { return reg.storage<T>(pool_id(type_hash<T>(), state)); }

    // null when the pool was never made
    template <typename T>
    auto* existing_pool(const ecs::registry_t& reg, state_e state)
    { return reg.storage<T>(pool_id(type_hash<T>(), state)); }

    template <typename T>
    auto* existing_pool(ecs::registry_t& reg, state_e state)
    {
        using pool_t = std::remove_reference_t<decltype(reg.storage<T>())>;
        return static_cast<pool_t*>(reg.storage(pool_id(type_hash<T>(), state)));
    }

    // the entity or one above it is turned off
    inline bool inactive(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const auto* tags = reg.storage<disabled_in_hierarchy_t>();
        return tags && tags->contains(entity);
    }

    template <typename T>
    state_e state_of(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        constexpr state_e STATES[] = {state_e::ON, state_e::OFF, state_e::INACTIVE};
        for (const state_e state : STATES)
        {
            const auto* p = existing_pool<T>(reg, state);
            if (p && p->contains(entity)) { return state; }
            if constexpr (always_enabled<T>) { break; }
        }
        return state_e::NONE;
    }

    // in any of its pools
    template <typename T>
    bool contains(const ecs::registry_t& reg, ecs::entity_t entity)
    { return state_of<T>(reg, entity) != state_e::NONE; }

    // in any of its pools, null without one
    template <typename T>
        requires(!std::is_empty_v<T>)
    T* find(ecs::registry_t& reg, ecs::entity_t entity)
    {
        const state_e state = state_of<T>(reg, entity);
        return state != state_e::NONE ? &existing_pool<T>(reg, state)->get(entity) : nullptr;
    }

    template <typename T>
        requires(!std::is_empty_v<T>)
    const T* find(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const state_e state = state_of<T>(reg, entity);
        return state != state_e::NONE ? &existing_pool<T>(reg, state)->get(entity) : nullptr;
    }

    // the value goes first, so the source pool's destroy hook sees an emptied-out value
    template <typename T>
    void move(ecs::registry_t& reg, ecs::entity_t entity, state_e from, state_e to)
    {
        auto& source = pool<T>(reg, from);
        auto& target = pool<T>(reg, to);
        if constexpr (std::is_empty_v<T>) { target.emplace(entity); }
        else
        {
            target.emplace(entity, std::move(source.get(entity)));
        }
        source.erase(entity);
    }

    // its own flag: false without one
    template <typename T>
    bool enabled(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const state_e state = state_of<T>(reg, entity);
        return state != state_e::NONE && state != state_e::OFF;
    }

    namespace detail { TAU_ENGINE_API void refuse(const char* type); }

    // at once: a view being iterated over T breaks
    template <typename T>
    void set_enabled_now(ecs::registry_t& reg, ecs::entity_t entity, bool enabled)
    {
        if constexpr (always_enabled<T>)
        {
            if (!enabled) { detail::refuse(entt::type_id<T>().name().data()); }
        }
        else
        {
            const state_e state = state_of<T>(reg, entity);
            if (state == state_e::NONE) { return; }
            const state_e target = !enabled ? state_e::OFF : inactive(reg, entity) ? state_e::INACTIVE : state_e::ON;
            if (state != target) { move<T>(reg, entity, state, target); }
        }
    }

    // follows the entity's state: ON <-> INACTIVE, OFF stays
    template <typename T>
    void set_active(ecs::registry_t& reg, ecs::entity_t entity, bool active)
    {
        const state_e state = state_of<T>(reg, entity);
        if (active && state == state_e::INACTIVE) { move<T>(reg, entity, state, state_e::ON); }
        else if (!active && state == state_e::ON) { move<T>(reg, entity, state, state_e::INACTIVE); }
    }

    // a new one goes where the entity's state puts it, one already there is replaced in its pool
    template <typename T, typename... Args>
    decltype(auto) add(ecs::registry_t& reg, ecs::entity_t entity, Args&&... args)
    {
        state_e state = state_of<T>(reg, entity);
        if (state == state_e::NONE)
        {
            state = !always_enabled<T> && inactive(reg, entity) ? state_e::INACTIVE : state_e::ON;
        }
        auto& p = pool<T>(reg, state);
        if constexpr (std::is_empty_v<T>)
        {
            if (!p.contains(entity)) { p.emplace(entity); }
        }
        else
        {
            if (p.contains(entity))
            {
                return p.patch(entity, [&](T& current) { current = T{std::forward<Args>(args)...}; });
            }
            return p.emplace(entity, std::forward<Args>(args)...);
        }
    }

    // from whichever pool holds it
    template <typename T>
    void remove(ecs::registry_t& reg, ecs::entity_t entity)
    {
        reg.remove<T>(entity);
        if constexpr (!always_enabled<T>)
        {
            for (const state_e state : {state_e::OFF, state_e::INACTIVE})
            {
                if (auto* p = existing_pool<T>(reg, state)) { p->remove(entity); }
            }
        }
    }

    // a reflected component type's calls, for code that knows it only by its reflection
    struct component_ops_t
    {
        state_e (*state)(const ecs::registry_t&, ecs::entity_t) = nullptr;
        void (*set_enabled)(ecs::registry_t&, ecs::entity_t, bool) = nullptr;
        void (*set_active)(ecs::registry_t&, ecs::entity_t, bool) = nullptr;
        bool always_enabled = false;
    };

    template <typename T>
    component_ops_t ops_of()
    { return {&state_of<T>, &set_enabled_now<T>, &set_active<T>, always_enabled<T>}; }

    // its own flag (no disabled_t)
    TAU_ENGINE_API bool enabled(const ecs::registry_t& reg, ecs::entity_t entity);
    // it and every entity above it on
    TAU_ENGINE_API bool enabled_in_hierarchy(const ecs::registry_t& reg, ecs::entity_t entity);

    // at the running stage's end, with the destroys (outside a stage: when the next frame starts); type: the
    // component's type hash, 0 for the entities themselves
    TAU_ENGINE_API void request(world_t& world, std::span<const ecs::entity_t> entities, u32_t type, bool enabled);
    // the entities' own flags and what follows from them at once (other requests stay queued)
    TAU_ENGINE_API void set_enabled_now(world_t& world, std::span<const ecs::entity_t> entities, bool enabled);

    // the requests, then the hierarchy states; outside any view
    TAU_ENGINE_API void apply(world_t& world);
    // the hierarchy states only (after a load, an undo, a snapshot)
    TAU_ENGINE_API void refresh(world_t& world);

    // a link change at the entity: its state may differ from its parent's now
    void mark(ecs::registry_t& reg, ecs::entity_t entity);
    void connect(ecs::registry_t& reg);
    // the queue dropped (the registry was cleared)
    void clear(ecs::registry_t& reg);
} // namespace tau::enabled_system
