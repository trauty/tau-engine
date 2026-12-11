#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include "json/json.hpp"
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct TAU_ENGINE_API prefab_t
    {
        static constexpr std::string_view type_key = "prefab";

        // a .tauscene image of its entities, nested prefabs expanded, no prefab tags: what a spawn decodes
        std::vector<u8> flat;
        // as saved, nested instances as entries: kept only while assets::keeps_sources() (the editor), else null
        nlohmann::json source;
        // its assets, and while sources are kept the prefabs it holds: loaded with it, kept while it is
        std::vector<asset_handle_t> refs;
        // new on every load and prefab_data::set_source: what a spawn prepared holds while it keeps it
        u32 generation = 0;

        static u32 next_generation();
    };

    // an asset a cooked prefab names: resolved by guid, the path recorded beside it
    struct prefab_ref_t
    {
        u64 type_id = 0;
        asset_guid_t guid = 0;
        std::string path;

        auto operator<=>(const prefab_ref_t&) const = default;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<prefab_t>
    {
        static std::optional<prefab_t> load(const std::string& path, std::span<const u8> bytes);
        static void deps(const prefab_t& prefab, std::vector<asset_handle_t>& out);
    };
} // namespace tau

namespace tau::serialization
{
    // a .tauprefab file: assets its flat entities name, the prefabs its source holds (loaded only with sources), the
    // flat entities' image, the source
    TAU_ENGINE_API std::vector<u8> encode_prefab(std::span<const prefab_ref_t> assets,
                                                 std::span<const prefab_ref_t> nested, std::span<const u8> flat,
                                                 const nlohmann::json& source);
    // the refs loaded (nested only while sources are kept), sorted, each once
    TAU_ENGINE_API std::vector<asset_handle_t> load_prefab_refs(std::span<const prefab_ref_t> assets,
                                                                std::span<const prefab_ref_t> nested);
} // namespace tau::serialization
