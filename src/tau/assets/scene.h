#pragma once

#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/math.h"

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    // a saved value; STRUCT fields, LIST elements and ASSET_REF_LIST entries (ASSET_REF values) are its children
    struct scene_property_t
    {
        u32 prop_hash = 0;
        // an enum's I32: its enumerator's name hash, the name in `str`
        u32 enum_name = 0;
        scene_value_type_e type = scene_value_type_e::I32;
        // ENTITY from JSON: `ref` an entity index + 1, not a guid
        bool ref_is_index = false;
        std::array<u8, MAX_POD_SIZE> pod{};

        // asset refs (and a list's entries): the type, the guid recorded beside the path in `str`
        u64 asset_type = 0;
        asset_guid_t guid = 0;
        // ENTITY: an entity guid, 0 for none
        u64 ref = 0;

        std::string prop_name;
        std::string str;
        std::vector<scene_property_t> children;
    };

    struct scene_component_t
    {
        u32 type_hash = 0;
        std::string type_name;
        std::vector<scene_property_t> properties;
        // JSON scenes only: the fields as saved, kept if the type is unknown
        std::string source_json;
    };

    struct scene_prefab_t
    {
        u64 instance = 0;
        u64 source = 0;

        bool root = false;
        asset_guid_t guid = 0;
        std::string path;
        std::vector<u64> removed;
        std::string unresolved;
    };

    struct scene_entity_t
    {
        u64 id = 0;
        u64 parent = 0;
        std::vector<scene_component_t> components;

        scene_prefab_t prefab;
    };

    struct scene_t
    {
        static constexpr std::string_view type_key = "scene";

        std::vector<scene_entity_t> entities;
        // older scene: ids made up
        bool generated_ids = false;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<scene_t>
    {
        static std::optional<scene_t> load(const std::string& path, std::span<const u8> bytes);
    };
} // namespace tau
