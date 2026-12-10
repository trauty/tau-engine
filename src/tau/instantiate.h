#pragma once

#include "tau/assets/scene.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/reflection.h"
#include "tau/reflection_visit.h"

#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau { struct world_t; }

// a scene's entities decoded once into component values (prepare), then created in a world as often as needed
// (commit): a spawn's prefab, later a scene load. Commit only adds: new entities, each component copied straight into
// the pool its on / off state names, so nothing moves and it is safe inside a stage
namespace tau::instantiate
{
    struct entity_t
    {
        // its id in the data (a prefab part's source)
        u64_t id = 0;
        // its parent among the entities; -1: none, or one it cannot link to
        i32 parent = -1;
        bool transform = false;
        // its own flag off: a disabled_t among its components
        bool off = false;
        // what no registered type took, as saved (unresolved_components_t); both empty: nothing
        std::string unresolved;
        std::string unknown_fields;
    };

    // one component type's values
    struct block_t
    {
        reflection::type_t type;
        const reflection::component_ops_t* ops = nullptr;
        reflection::func_t on_changed;
        // its saved fields holding an entity somewhere: a copy is remapped through them; none: copied as it is
        std::vector<reflection::field_t> entity_fields;
        std::vector<u32_t> entities;
        // the component's own flag off
        std::vector<u8_t> off;
        // an entity field holds an index into the entities
        std::vector<reflection::any_t> values;
    };

    struct prepared_t
    {
        const reflection::ctx_t* ctx = nullptr;
        std::vector<entity_t> entities;
        std::vector<block_t> blocks;
        // nested structs holding entities: their fields that do, by type hash
        std::vector<std::pair<entt::id_type, std::vector<reflection::field_t>>> struct_entity_fields;
    };

    // owner: names the data in warnings
    prepared_t prepare(const reflection::ctx_t& ctx, const scene_t& scene, std::string_view owner);

    struct commit_desc_t
    {
        // the entities with a transform and no parent of their own go below it, as its last children
        ecs::entity_t parent = ecs::NULL_ENTITY;
        // the first entity starts turned off
        bool first_off = false;
    };

    // guids: one per entity, free in the world; created: the new entities in the prepared order
    void commit(world_t& world, const prepared_t& prepared, const commit_desc_t& desc, std::span<const u64_t> guids,
                std::vector<ecs::entity_t>& created);
} // namespace tau::instantiate
