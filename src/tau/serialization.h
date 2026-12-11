#pragma once

#include "tau/assets/scene.h"
#include "tau/defines.h"
#include "tau/hash.h"
#include "tau/nameof.h"
#include "tau/world.h"

#include "json/json.hpp"
#include <entt/core/type_info.hpp>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::serialization
{
    // a field moved into a nested struct (fields grouped): its old flat key read into the group's field; group null:
    // the field is gone, its saved value dropped without the unknown-field warning
    struct field_move_t
    {
        const char* from;
        const char* group = nullptr;
        const char* to = nullptr;
    };
    // once per type, from its reflection; scenes, prefabs and data assets saved before the move migrate as they load
    // or cook. Keys: the data type hash (data assets) and entt's type info hash (reflected values)
    TAU_ENGINE_API void register_field_moves(u32_t data_hash, u32_t info_hash, std::span<const field_move_t> moves);
    template <typename T>
    void register_field_moves(std::span<const field_move_t> moves)
    { register_field_moves(hash_string(type_key<T>()), entt::type_hash<T>::value(), moves); }
    // the type's moved flat fields regrouped in place (either key); false: nothing moved
    TAU_ENGINE_API bool migrate_fields(u32_t type_hash, std::vector<scene_property_t>& props);

    // assigns guids, instances become one entry each
    TAU_ENGINE_API nlohmann::json serialize_scene(tau::world_t& world);
    // returns created entities in scene order, instances expanded
    TAU_ENGINE_API std::vector<ecs::entity_t> deserialize_scene(tau::world_t& world, const nlohmann::json& scene_data);

    // a scene or prefab file as read: entities and members of the wrong JSON type dropped with a warning, so every
    // later reader may take the shape for granted; false: not an object. Then migrate_entities
    TAU_ENGINE_API bool check_entities(nlohmann::json& doc, std::string_view source);
    // saved entities to the current shape, in entities and instance overrides: components saved under a renamed type's
    // earlier key get its key now, then the types' migrations run (reflection::component_t::migrate); logged once
    TAU_ENGINE_API void migrate_entities(nlohmann::json& doc, std::string_view source);

    TAU_ENGINE_API scene_t scene_from_json(const nlohmann::json& scene_data);
    // a .tauscene image (asset_loader_t<scene_t>::load reads it back)
    TAU_ENGINE_API std::string encode_scene(const scene_t& scene);
    // false: logged, the old file kept
    TAU_ENGINE_API bool write_scene_binary(const scene_t& scene, const std::string& output_path);
    // at once, in the active scene (the editor, tools; a game loads through scene::load): only adds, safe inside a
    // stage
    TAU_ENGINE_API std::vector<ecs::entity_t> instantiate_scene(tau::world_t& world, const scene_t& scene);

    // one entity for undo: guid, parent, next sibling, components, refs as guids
    TAU_ENGINE_API nlohmann::json serialize_entity(tau::world_t& world, ecs::entity_t entity);
    // the same for many, the component types looked up once
    TAU_ENGINE_API std::vector<nlohmann::json> serialize_entities(tau::world_t& world,
                                                                  std::span<const ecs::entity_t> entities);

    struct entity_state_t
    {
        u64_t guid = 0;
        const nlohmann::json* state = nullptr;
    };

    // creates missing, replaces existing in place so refs stay valid
    TAU_ENGINE_API void apply_entities(tau::world_t& world, std::span<const entity_state_t> states);

    // copies under new guids: old -> new, refs among them follow
    TAU_ENGINE_API void duplicate_entities(tau::world_t& world, std::span<const ecs::entity_t> entities,
                                           const std::unordered_map<u64_t, u64_t>& new_guids);

    TAU_ENGINE_API void remap_entity_refs(nlohmann::json& components,
                                          const std::unordered_map<u64_t, u64_t>& new_guids);

    TAU_ENGINE_API std::vector<ecs::entity_t> find_referrers(tau::world_t& world,
                                                             std::span<const ecs::entity_t> targets);

    // asset ref: {"g": guid, "p": path}, no guid if path only
    TAU_ENGINE_API nlohmann::json asset_ref(asset_handle_t handle);

    TAU_ENGINE_API void collect_asset_refs(tau::world_t& world, std::vector<asset_handle_t>& out);

    struct unknown_key_t
    {
        std::string component;
        std::string field;
        std::string enum_value;

        bool operator==(const unknown_key_t&) const = default;
    };

    TAU_ENGINE_API std::vector<unknown_key_t> unknown_keys(const tau::world_t& world, const scene_t& scene);
} // namespace tau::serialization
