#pragma once

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/defines.h"

#include "json/json.hpp"
#include <functional>
#include <span>
#include <string>
#include <vector>

// scene stores an instance as one entry at its root:
// the prefab, which guid each prefab entity has here, and the fields that differ from the prefab
// expand turns entries into entity states, collapse turns an instance's states back into an entry
// prefabs hold instance entries too (nested); instances read the flat data:
// nested entries expanded, nested parts tagged one level deep, keyed by their guid in the prefab
namespace tau::prefab_data
{
    // prefab data by guid + recorded path, null if missing
    using raw_lookup_t = std::function<const nlohmann::json*(asset_guid_t guid, const std::string& path)>;
    // same, flat data
    using lookup_t = raw_lookup_t;

    // a part's guid from its instance's and its prefab entity's: an entry without a stored one, every spawned part
    TAU_ENGINE_API u64_t part_id(u64_t instance, u64_t source);

    // loaded prefab assets' sources (kept only while assets::keeps_sources())
    TAU_ENGINE_API const nlohmann::json* asset_raw(asset_guid_t guid, const std::string& path);
    // flat data from raw, memoized per returned lookup, a prefab holding itself counts as missing; data without
    // instance entries is its own flat data (the pointer raw gave)
    TAU_ENGINE_API lookup_t flattening(raw_lookup_t raw);
    // the loaded prefabs' flat data, kept across lookups by the generations it read (a prefab nesting nothing answers
    // with its source; one missing a nested prefab is built again per lookup). An answer is valid while its lookup
    // lives and no prefab changes (set_source, a reload) or is collected; Debug logs a lookup used after a prefab it
    // answered changed. Main thread
    TAU_ENGINE_API lookup_t asset_lookup();
    // bumped whenever asset_lookup builds flat data again: the same pointer under the same version is the same data
    TAU_ENGINE_API u64_t asset_flat_version();
    TAU_ENGINE_API const nlohmann::json* lookup_asset(const lookup_t& lookup, asset_handle_t prefab);

    // raw prefab data holds target somewhere down its nested instances
    TAU_ENGINE_API bool holds(const nlohmann::json& prefab_data, const nlohmann::json* target, const raw_lookup_t& raw);

    // what a cooked prefab holds, from its source: the flat entities' image (no prefab tags: a spawn tags every part
    // with its own instance), the assets they name, the prefabs the source holds (nested instances, not deeper)
    struct built_t
    {
        std::string flat;
        std::vector<prefab_ref_t> assets;
        std::vector<prefab_ref_t> nested;
    };
    TAU_ENGINE_API built_t build(const nlohmann::json& source, const lookup_t& lookup);

    // the editor's change of a loaded prefab in memory: its source set, its flat data and refs rebuilt from the
    // sources, the same for every loaded prefab holding it; each gets a new generation (spawns prepare again).
    // Needs assets::keeps_sources(); false: not loaded
    TAU_ENGINE_API bool set_source(asset_t<prefab_t> prefab, nlohmann::json source);

    TAU_ENGINE_API bool is_instance_entry(const nlohmann::json& entity);

    // instance entries replaced by their parts in place
    TAU_ENGINE_API nlohmann::json expand(const nlohmann::json& scene_data, const lookup_t& lookup);
    // parts of one instance, root first; missing prefab leaves the root
    TAU_ENGINE_API std::vector<nlohmann::json> expand_instance(const nlohmann::json& entry,
                                                               const nlohmann::json* prefab_data);

    // entry for an instance's part states, any order
    TAU_ENGINE_API nlohmann::json collapse_instance(const nlohmann::json* prefab_data,
                                                    std::span<const nlohmann::json> parts);
    // expand undone: instance parts back into entries at their root's place,
    // parts whose root is not among the states become plain
    TAU_ENGINE_API nlohmann::json collapse(std::span<const nlohmann::json> states, const lookup_t& lookup);

    // prefab_part / prefab / removed / unresolved of a state, instance guid remapped
    TAU_ENGINE_API nlohmann::json tags_of(const nlohmann::json& state, u64_t instance);
    TAU_ENGINE_API void strip_tags(nlohmann::json& state);

    TAU_ENGINE_API nlohmann::json new_instance(const nlohmann::json& prefab_data, const nlohmann::json& prefab_ref);

    // what a part is compared with: its prefab entity's components, entity refs as the instance's guids (parts: the
    // instance's states, guid and prefab_part enough); null when the prefab has no entity source
    TAU_ENGINE_API nlohmann::json part_reference(const nlohmann::json* prefab_data,
                                                 std::span<const nlohmann::json> parts, u64_t source);
    // what one part's state changes against its reference:
    // {"components": {component: {field: value}}, "removed": [component]}, empty when nothing
    TAU_ENGINE_API nlohmann::json diff_part(const nlohmann::json& reference, const nlohmann::json& part);
} // namespace tau::prefab_data
