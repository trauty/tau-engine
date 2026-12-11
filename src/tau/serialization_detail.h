#pragma once

#include "tau/assets/scene.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/reflection.h"
#include "tau/reflection_visit.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include "json/json.hpp"
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::serialization::detail
{
    struct entity_refs_t
    {
        const tau::ecs::registry_t* reg = nullptr;
        const std::unordered_map<u64, tau::ecs::entity_t>* by_file_id = nullptr;
        bool search_world = false;

        u64 encode(tau::ecs::entity_t entity) const { return reg ? tau::guid_system::of(*reg, entity) : 0; }

        tau::ecs::entity_t decode(u64 file_id) const
        {
            if (by_file_id)
            {
                const auto it = by_file_id->find(file_id);
                if (it != by_file_id->end()) { return it->second; }
            }
            return search_world && reg ? tau::guid_system::find(*reg, file_id) : tau::ecs::NULL_ENTITY;
        }
    };

    bool is_numeric_key(const std::string& key);
    u32 key_to_hash(const std::string& key);
    std::string describe_key(const std::string& name, u32 hash);
    // an asset ref's guid and path; 0 / empty when missing or not one
    asset_guid_t ref_guid(const nlohmann::json& ref);
    std::string ref_path(const nlohmann::json& ref);

    struct pool_type_t
    {
        const tau::reflection::type_t* type = nullptr;
        const tau::reflection::component_ops_t* ops = nullptr;
        tau::enabled_system::state_e state = tau::enabled_system::state_e::ON;
    };
    // the reflected component types' pools by pool id: each type's own (ON) and its OFF / INACTIVE pools
    std::unordered_map<u32, pool_type_t> component_types_by_pool();

    // a component's own flag, saved only while it is off: a key no field can have
    inline constexpr const char* ENABLED_KEY = "$enabled";
    inline constexpr u32 ENABLED_HASH = tau::hash_string("$enabled");
    nlohmann::json enabled_field(bool enabled);
    // the flag read out of a component's properties, none without one; `rest` gets the others when there was one
    std::optional<bool> take_enabled(const std::vector<scene_property_t>& props, std::vector<scene_property_t>& rest);
    // parents before children, siblings in order, entities without a transform last
    std::vector<tau::ecs::entity_t> hierarchy_order(tau::ecs::registry_t& reg);

    // a reflected value's tag in scenes and prefabs
    constexpr scene_value_type_e scene_tag(tau::reflection::kind_e kind)
    {
        using tau::reflection::kind_e;
        switch (kind)
        {
        case kind_e::BOOL: return scene_value_type_e::BOOL;
        case kind_e::I8: return scene_value_type_e::I8;
        case kind_e::U8: return scene_value_type_e::U8;
        case kind_e::I16: return scene_value_type_e::I16;
        case kind_e::U16: return scene_value_type_e::U16;
        case kind_e::I32: return scene_value_type_e::I32;
        case kind_e::U32: return scene_value_type_e::U32;
        case kind_e::I64: return scene_value_type_e::I64;
        case kind_e::U64: return scene_value_type_e::U64;
        case kind_e::F32: return scene_value_type_e::F32;
        case kind_e::F64: return scene_value_type_e::F64;
        case kind_e::VEC2: return scene_value_type_e::VEC2;
        case kind_e::VEC3: return scene_value_type_e::VEC3;
        case kind_e::VEC4: return scene_value_type_e::VEC4;
        case kind_e::QUAT: return scene_value_type_e::QUAT;
        case kind_e::STRING: return scene_value_type_e::STRING;
        case kind_e::ENTITY: return scene_value_type_e::ENTITY;
        case kind_e::ASSET: return scene_value_type_e::ASSET_REF;
        case kind_e::ASSET_LIST: return scene_value_type_e::ASSET_REF_LIST;
        case kind_e::LIST: return scene_value_type_e::LIST;
        case kind_e::STRUCT: return scene_value_type_e::STRUCT;
        // an enum is saved as an I32 and its enumerator's name
        default: return scene_value_type_e::I32;
        }
    }

    nlohmann::json encode_fields(const tau::reflection::type_t& type, const void* object, const entity_refs_t& refs);

    bool parse_value(const nlohmann::json& val, const std::string& prop_key, scene_property_t& prop);
    void adopt_index_refs(std::vector<scene_property_t>& props, bool generated_ids);

    void apply_fields(tau::reflection::ref_t object, const std::vector<scene_property_t>& props,
                      const entity_refs_t& refs, const std::string& owner, std::vector<std::string>* unknown = nullptr);

    bool first_warning(const std::string& key);

    nlohmann::json pod_to_json(pod_layout_t layout, const u8* bytes);
    bool pod_from_json(pod_layout_t layout, const nlohmann::json& value, u8* out);
} // namespace tau::serialization::detail
