#include "prefab_data.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene.h"
#include "tau/assets/scene_format.h"
#include "tau/guid.h"
#include "tau/guid_json.h"
#include "tau/log.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace tau::prefab_data
{
    namespace
    {
        using serialization::detail::ref_guid;
        using serialization::detail::ref_path;

        const nlohmann::json& entities_of(const nlohmann::json* prefab_data)
        {
            static const nlohmann::json none = nlohmann::json::array();
            if (!prefab_data || !prefab_data->contains("entities")) { return none; }
            return (*prefab_data)["entities"];
        }

        bool is_tagged(const nlohmann::json& value)
        {
            if (!value.is_object()) { return false; }
            const auto ty = value.find("ty");
            return ty != value.end() && ty->is_number_integer() && value.contains("v");
        }

        bool is_tagged_as(const nlohmann::json& value, scene_value_type_e type)
        { return is_tagged(value) && value["ty"].get<i64_t>() == static_cast<i64_t>(type); }

        // asset ref = guid (paths go stale on rename); guid spellings compared parsed
        bool same_ref(const nlohmann::json& a, const nlohmann::json& b)
        {
            const asset_guid_t ga = ref_guid(a);
            return ga != 0 ? ga == ref_guid(b) : ref_path(a) == ref_path(b);
        }

        bool same_ref_list(const nlohmann::json& a, const nlohmann::json& b)
        {
            if (!a.is_object() || !b.is_object() || a.value("t", nlohmann::json{}) != b.value("t", nlohmann::json{}))
            {
                return false;
            }
            const nlohmann::json ea = a.value("e", nlohmann::json::array());
            const nlohmann::json eb = b.value("e", nlohmann::json::array());
            if (!ea.is_array() || !eb.is_array() || ea.size() != eb.size()) { return false; }
            for (std::size_t i = 0; i < ea.size(); i++)
            {
                if (!same_ref(ea[i], eb[i])) { return false; }
            }
            return true;
        }

        // numbers exactly: saved floats round-trip bit for bit, so any difference is an edit
        bool same(const nlohmann::json& a, const nlohmann::json& b)
        {
            // tagged values by tag, not shape: a game struct may have fields t / g
            if (is_tagged(a) && is_tagged(b))
            {
                if (a.contains("n") && b.contains("n")) { return a["n"] == b["n"]; }
                if (a["ty"] != b["ty"]) { return false; }
                switch (static_cast<scene_value_type_e>(a["ty"].get<i64_t>()))
                {
                case scene_value_type_e::ASSET_REF: return same_ref(a["v"], b["v"]);
                case scene_value_type_e::ASSET_REF_LIST: return same_ref_list(a["v"], b["v"]);
                default: return same(a["v"], b["v"]);
                }
            }
            if (a.is_number() && b.is_number()) { return a.get<f64>() == b.get<f64>(); }
            if (a.type() != b.type() || a.size() != b.size()) { return false; }
            if (a.is_array())
            {
                for (std::size_t i = 0; i < a.size(); i++)
                {
                    if (!same(a[i], b[i])) { return false; }
                }
                return true;
            }
            if (a.is_object())
            {
                for (const auto& [key, value] : a.items())
                {
                    if (!b.contains(key) || !same(value, b[key])) { return false; }
                }
                return true;
            }
            return a == b;
        }

        bool both_structs(const nlohmann::json& a, const nlohmann::json& b)
        {
            return is_tagged_as(a, scene_value_type_e::STRUCT) && is_tagged_as(b, scene_value_type_e::STRUCT) &&
                   a["v"].is_object() && b["v"].is_object();
        }

        // null when equal; structs keep changed fields, lists stay whole
        nlohmann::json diff_value(const nlohmann::json& ref, const nlohmann::json& value)
        {
            if (!both_structs(ref, value)) { return same(ref, value) ? nlohmann::json{} : value; }

            const nlohmann::json& ref_fields = ref["v"];
            nlohmann::json changed = nlohmann::json::object();
            for (const auto& [field, child] : value["v"].items())
            {
                if (!ref_fields.contains(field))
                {
                    changed[field] = child;
                    continue;
                }
                nlohmann::json diff = diff_value(ref_fields[field], child);
                if (!diff.is_null()) { changed[field] = std::move(diff); }
            }
            if (changed.empty()) { return {}; }
            return {
                {"ty", value["ty"]       },
                {"v",  std::move(changed)}
            };
        }

        // partial structs merge per field; whole-struct overrides are full partials
        void merge_value(nlohmann::json& target, const nlohmann::json& value)
        {
            if (!both_structs(target, value))
            {
                target = value;
                return;
            }
            nlohmann::json& fields = target["v"];
            for (const auto& [field, child] : value["v"].items())
            {
                if (fields.contains(field)) { merge_value(fields[field], child); }
                else
                {
                    fields[field] = child;
                }
            }
        }

        nlohmann::json diff_components(const nlohmann::json& reference, const nlohmann::json& components)
        {
            nlohmann::json changed = nlohmann::json::object();
            for (const auto& [key, fields] : components.items())
            {
                if (!reference.contains(key))
                {
                    changed[key] = fields;
                    continue;
                }
                const nlohmann::json& ref = reference[key];
                for (const auto& [field, value] : fields.items())
                {
                    if (!ref.contains(field))
                    {
                        changed[key][field] = value;
                        continue;
                    }
                    nlohmann::json diff = diff_value(ref[field], value);
                    if (!diff.is_null()) { changed[key][field] = std::move(diff); }
                }
                // the flag is saved only while off: on here against off in the prefab says so
                if (ref.contains(serialization::detail::ENABLED_KEY) &&
                    !fields.contains(serialization::detail::ENABLED_KEY))
                {
                    changed[key][serialization::detail::ENABLED_KEY] = serialization::detail::enabled_field(true);
                }
            }

            nlohmann::json removed = nlohmann::json::array();
            for (const auto& [key, fields] : reference.items())
            {
                if (!components.contains(key)) { removed.push_back(key); }
            }

            nlohmann::json out = nlohmann::json::object();
            if (!changed.empty()) { out["components"] = std::move(changed); }
            if (!removed.empty()) { out["removed"] = std::move(removed); }
            return out;
        }

        void apply_overrides(nlohmann::json& components, const nlohmann::json& overrides)
        {
            const nlohmann::json changed = overrides.value("components", nlohmann::json::object());
            for (const auto& [key, fields] : changed.items())
            {
                if (!components.contains(key)) { components[key] = fields; }
                else
                {
                    nlohmann::json& target = components[key];
                    for (const auto& [field, value] : fields.items())
                    {
                        if (target.contains(field)) { merge_value(target[field], value); }
                        else
                        {
                            target[field] = value;
                        }
                    }
                }
            }
            for (const nlohmann::json& key : overrides.value("removed", nlohmann::json::array()))
            {
                if (key.is_string()) { components.erase(key.get<std::string>()); }
            }
        }

        std::unordered_set<u64_t> removed_sources(const nlohmann::json& entities, const nlohmann::json& removed)
        {
            std::unordered_set<u64_t> out;
            for (const nlohmann::json& g : removed) { out.insert(guid::from_json(g)); }

            for (const nlohmann::json& e : entities)
            {
                if (out.contains(guid::member(e, "parent"))) { out.insert(guid::member(e, "id")); }
            }
            return out;
        }

        struct part_map_t
        {
            u64_t root_source = 0;
            std::unordered_map<u64_t, u64_t> to_instance;
            std::unordered_map<u64_t, const nlohmann::json*> by_source;
        };

        // prefab entity as a part with no overrides, nested tags belong to the prefab
        nlohmann::json reference_state(const nlohmann::json& e, const part_map_t& map)
        {
            nlohmann::json state = e;
            strip_tags(state);
            serialization::remap_entity_refs(state["components"], map.to_instance);
            return state;
        }

        u64_t part_instance(const nlohmann::json& state)
        { return guid::member(state.value("prefab_part", nlohmann::json::object()), "instance"); }

        u64_t part_source(const nlohmann::json& state)
        { return guid::member(state.value("prefab_part", nlohmann::json::object()), "source"); }

        part_map_t map_parts(const nlohmann::json* prefab_data, std::span<const nlohmann::json> parts)
        {
            part_map_t map;
            const nlohmann::json& entities = entities_of(prefab_data);
            if (!entities.empty()) { map.root_source = guid::member(entities[0], "id"); }

            for (const nlohmann::json& part : parts)
            {
                const u64_t source = part_source(part);
                map.to_instance[source] = guid::member(part, "id");
                map.by_source[source] = &part;
            }
            return map;
        }
    } // namespace

    namespace
    {
        constexpr const char* TAG_KEYS[] = {"prefab_part", "prefab", "removed", "unresolved"};

        // without instance entries the flat data is the data itself
        bool nests(const nlohmann::json& data)
        {
            const nlohmann::json& entities = entities_of(&data);
            return std::any_of(entities.begin(), entities.end(),
                               [](const nlohmann::json& e) { return is_instance_entry(e); });
        }

        // a raw lookup's flat data, memoized for the returned lookup (the cooker, the editor's swapped sources)
        struct flat_cache_t
        {
            raw_lookup_t raw;
            std::unordered_map<const nlohmann::json*, nlohmann::json> done;
            std::unordered_set<const nlohmann::json*> busy;
        };

        const nlohmann::json* flat_of(flat_cache_t& cache, asset_guid_t guid, const std::string& path)
        {
            const nlohmann::json* raw = cache.raw(guid, path);
            if (!raw || !nests(*raw)) { return raw; }
            if (const auto it = cache.done.find(raw); it != cache.done.end()) { return &it->second; }
            if (cache.busy.contains(raw))
            {
                TAU_LOG_ERROR("PREFAB", "Prefab {} holds itself", path);
                return nullptr;
            }

            cache.busy.insert(raw);
            nlohmann::json flat =
                expand(*raw, [&cache](asset_guid_t g, const std::string& p) { return flat_of(cache, g, p); });
            cache.busy.erase(raw);
            return &cache.done.emplace(raw, std::move(flat)).first->second;
        }

        // the loaded prefabs' flat data across lookups: an entry holds while every prefab it read keeps its
        // generation; a prefab nesting nothing keeps no copy (its source is its flat data)
        struct read_t
        {
            asset_handle_t handle;
            u32_t generation = 0;
        };

        struct kept_t
        {
            // itself first
            std::vector<read_t> read;
            // null: the source
            nlohmann::json flat;
        };

        std::unordered_map<asset_guid_t, kept_t> g_kept;
        u64_t g_kept_version = 0;

        bool holds_up(std::span<const read_t> read)
        {
            return std::all_of(read.begin(), read.end(),
                               [](const read_t& r)
                               {
                                   const prefab_t* prefab = assets::get(asset_t<prefab_t>{r.handle});
                                   return prefab && prefab->generation == r.generation;
                               });
        }

        // entries of prefabs gone (collected) or changed
        void sweep_kept()
        {
            std::erase_if(g_kept, [](const auto& entry) { return !holds_up(entry.second.read); });
        }

        // one asset_lookup()'s own state
        struct lookup_state_t
        {
            // flat data that met a missing prefab: not kept (it may load later), held for this lookup
            std::unordered_map<asset_guid_t, nlohmann::json> partial;
            std::unordered_set<asset_guid_t> busy;
#ifndef NDEBUG
            // what it answered: a prefab change after that makes its answers stale
            std::vector<read_t> answered;
#endif
        };

        // flat data of a loaded prefab with a source; read gets what it took, false in complete: a prefab missing
        const nlohmann::json* kept_flat(lookup_state_t& state, asset_handle_t handle, std::vector<read_t>& read,
                                        bool& complete)
        {
            const prefab_t* prefab = assets::get(asset_t<prefab_t>{handle});
            if (!prefab || !prefab->source.is_object())
            {
                complete = false;
                return nullptr;
            }

            const asset_guid_t guid = handle.guid;
            if (const auto it = g_kept.find(guid); it != g_kept.end() && holds_up(it->second.read))
            {
                read.insert(read.end(), it->second.read.begin(), it->second.read.end());
                return it->second.flat.is_null() ? &prefab->source : &it->second.flat;
            }
            if (const auto it = state.partial.find(guid); it != state.partial.end())
            {
                complete = false;
                return &it->second;
            }
            if (state.busy.contains(guid))
            {
                TAU_LOG_ERROR("PREFAB", "Prefab {} holds itself", assets::path_of(handle));
                complete = false;
                return nullptr;
            }

            std::vector<read_t> own = {
                {handle, prefab->generation}
            };
            bool own_complete = true;
            nlohmann::json flat;
            if (nests(prefab->source))
            {
                state.busy.insert(guid);
                flat = expand(prefab->source,
                              [&](asset_guid_t g, const std::string& p) -> const nlohmann::json*
                              {
                                  const std::string ref = assets::resolve(g, p);
                                  const asset_handle_t nested =
                                      ref.empty() ? asset_handle_t{} : assets::load<prefab_t>(ref).handle;
                                  return kept_flat(state, nested, own, own_complete);
                              });
                state.busy.erase(guid);
            }

            g_kept_version++;
            read.insert(read.end(), own.begin(), own.end());
            if (!own_complete)
            {
                complete = false;
                g_kept.erase(guid);
                return &(state.partial[guid] = std::move(flat));
            }

            kept_t& kept = g_kept[guid] = kept_t{std::move(own), std::move(flat)};
            return kept.flat.is_null() ? &prefab->source : &kept.flat;
        }

        const nlohmann::json* entry_target(const nlohmann::json& entry, const raw_lookup_t& lookup)
        {
            const nlohmann::json ref = entry.value("prefab", nlohmann::json::object());
            if (!ref.is_object()) { return nullptr; }
            return lookup(ref_guid(ref), ref_path(ref));
        }

        bool holds_in(const nlohmann::json& data, const nlohmann::json* target, const raw_lookup_t& raw,
                      std::unordered_set<const nlohmann::json*>& seen)
        {
            for (const nlohmann::json& e : entities_of(&data))
            {
                if (!is_instance_entry(e)) { continue; }

                const nlohmann::json* inner = entry_target(e, raw);
                if (!inner) { continue; }
                if (inner == target) { return true; }
                if (seen.insert(inner).second && holds_in(*inner, target, raw, seen)) { return true; }
            }
            return false;
        }

        void collect_refs(const scene_property_t& prop, std::vector<prefab_ref_t>& out)
        {
            if (prop.type == scene_value_type_e::ASSET_REF && (prop.guid != 0 || !prop.str.empty()))
            {
                out.push_back({prop.asset_type, prop.guid, prop.str});
            }
            if (prop.type == scene_value_type_e::ASSET_REF_LIST)
            {
                for (std::size_t i = 0; i < prop.strs.size(); i++)
                {
                    const asset_guid_t guid = i < prop.guids.size() ? prop.guids[i] : 0;
                    if (guid != 0 || !prop.strs[i].empty()) { out.push_back({prop.asset_type, guid, prop.strs[i]}); }
                }
            }
            for (const scene_property_t& child : prop.children) { collect_refs(child, out); }
        }

        bool is_root_state(const nlohmann::json& state)
        {
            if (!state.contains("prefab")) { return false; }
            const u64_t instance = part_instance(state);
            return instance == 0 || instance == guid::member(state, "id");
        }
    } // namespace

    u64_t part_id(u64_t instance, u64_t source)
    {
        u64_t x = instance ^ (source + 0x9e3779b97f4a7c15ull + (instance << 6) + (instance >> 2));
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        x ^= x >> 31;
        return x != 0 ? x : 1;
    }

    const nlohmann::json* asset_raw(asset_guid_t guid, const std::string& path)
    {
        const std::string ref = assets::resolve(guid, path);
        if (ref.empty()) { return nullptr; }

        const prefab_t* prefab = assets::get(assets::load<prefab_t>(ref));
        return prefab && prefab->source.is_object() ? &prefab->source : nullptr;
    }

    lookup_t flattening(raw_lookup_t raw)
    {
        auto cache = std::make_shared<flat_cache_t>();
        cache->raw = std::move(raw);
        return [cache](asset_guid_t guid, const std::string& path) { return flat_of(*cache, guid, path); };
    }

    lookup_t asset_lookup()
    {
        sweep_kept();
        auto state = std::make_shared<lookup_state_t>();
        return [state](asset_guid_t guid, const std::string& path) -> const nlohmann::json*
        {
#ifndef NDEBUG
            if (!holds_up(state->answered))
            {
                TAU_LOG_ERROR("PREFAB", "A prefab lookup was used after a prefab it answered changed");
            }
#endif
            const std::string ref = assets::resolve(guid, path);
            if (ref.empty()) { return nullptr; }

            std::vector<read_t> read;
            bool complete = true;
            const nlohmann::json* flat = kept_flat(*state, assets::load<prefab_t>(ref).handle, read, complete);
#ifndef NDEBUG
            state->answered.insert(state->answered.end(), read.begin(), read.end());
#endif
            return flat;
        };
    }

    u64_t asset_flat_version() { return g_kept_version; }

    const nlohmann::json* lookup_asset(const lookup_t& lookup, asset_handle_t prefab)
    { return prefab.is_valid() ? lookup(prefab.guid, assets::path_of(prefab)) : nullptr; }

    bool holds(const nlohmann::json& prefab_data, const nlohmann::json* target, const raw_lookup_t& raw)
    {
        std::unordered_set<const nlohmann::json*> seen;
        return target && holds_in(prefab_data, target, raw, seen);
    }

    built_t build(const nlohmann::json& source, const lookup_t& lookup)
    {
        scene_t scene = serialization::scene_from_json(expand(source, lookup));

        built_t out;
        for (scene_entity_t& entity : scene.entities)
        {
            for (const scene_component_t& component : entity.components)
            {
                for (const scene_property_t& prop : component.properties) { collect_refs(prop, out.assets); }
            }
            if (entity.prefab.root && (entity.prefab.guid != 0 || !entity.prefab.path.empty()))
            {
                out.nested.push_back({get_type_id<prefab_t>(), entity.prefab.guid, entity.prefab.path});
            }
            entity.prefab = {};
        }
        for (std::vector<prefab_ref_t>* refs : {&out.assets, &out.nested})
        {
            std::sort(refs->begin(), refs->end());
            refs->erase(std::unique(refs->begin(), refs->end()), refs->end());
        }
        out.flat = serialization::encode_scene(scene);
        return out;
    }

    bool set_source(asset_t<prefab_t> handle, nlohmann::json source)
    {
        prefab_t* changed = assets::get(handle);
        if (!changed) { return false; }
        changed->source = std::move(source);

        std::vector<asset_t<prefab_t>> stale = {handle};
        for (const asset_handle_t other : assets::loaded(get_type_id<prefab_t>()))
        {
            const prefab_t* prefab = assets::get(asset_t<prefab_t>{other});
            if (other != handle.handle && prefab && prefab->source.is_object() &&
                holds(prefab->source, &changed->source, &asset_raw))
            {
                stale.push_back(asset_t<prefab_t>{other});
            }
        }

        // new generations first: a holder's build must not take the changed one's kept flat data
        for (const asset_t<prefab_t> rebuilt : stale)
        {
            assets::get(rebuilt)->generation = prefab_t::next_generation();
        }

        const lookup_t lookup = asset_lookup();
        for (const asset_t<prefab_t> rebuilt : stale)
        {
            prefab_t* prefab = assets::get(rebuilt);
            const built_t built = build(prefab->source, lookup);
            prefab->flat.assign(built.flat.begin(), built.flat.end());
            prefab->refs = serialization::load_prefab_refs(built.assets, built.nested);
        }
        return true;
    }

    nlohmann::json tags_of(const nlohmann::json& state, u64_t instance)
    {
        nlohmann::json tags = nlohmann::json::object();
        for (const char* key : TAG_KEYS)
        {
            if (state.contains(key)) { tags[key] = state[key]; }
        }
        if (tags.contains("prefab_part")) { tags["prefab_part"]["instance"] = guid::to_json(instance); }
        return tags;
    }

    void strip_tags(nlohmann::json& state)
    {
        for (const char* key : TAG_KEYS) { state.erase(key); }
    }

    bool is_instance_entry(const nlohmann::json& entity)
    { return entity.is_object() && entity.contains("prefab") && !entity.contains("components"); }

    nlohmann::json expand(const nlohmann::json& scene_data, const lookup_t& lookup)
    {
        nlohmann::json out = scene_data;
        if (!scene_data.contains("entities")) { return out; }

        nlohmann::json entities = nlohmann::json::array();
        for (const nlohmann::json& entity : scene_data["entities"])
        {
            if (!is_instance_entry(entity))
            {
                entities.push_back(entity);
                continue;
            }

            const nlohmann::json ref = entity["prefab"];
            const nlohmann::json* data = lookup(ref_guid(ref), ref_path(ref));
            if (!data) { TAU_LOG_ERROR("PREFAB", "Prefab {} is missing, its instance stays empty", ref.dump()); }

            for (nlohmann::json& part : expand_instance(entity, data)) { entities.push_back(std::move(part)); }
        }

        out["entities"] = std::move(entities);
        return out;
    }

    std::vector<nlohmann::json> expand_instance(const nlohmann::json& entry, const nlohmann::json* prefab_data)
    {
        const u64_t root_id = guid::member(entry, "id");
        const nlohmann::json& entities = entities_of(prefab_data);
        const nlohmann::json parts = entry.value("parts", nlohmann::json::object());
        const nlohmann::json overrides = entry.value("overrides", nlohmann::json::object());

        auto tag = [&](nlohmann::json& state, u64_t source)
        {
            state["prefab_part"] = {
                {"instance", guid::to_json(root_id)},
                {"source",   guid::to_json(source) }
            };
        };

        // no prefab: root only, entry kept for saving
        if (entities.empty())
        {
            nlohmann::json root = {
                {"id", entry.value("id", nlohmann::json{})},
                {"parent", entry.value("parent", nlohmann::json{})},
                {"components", nlohmann::json::object()},
                {"prefab", entry["prefab"]},
                {"removed", entry.value("removed", nlohmann::json::array())},
                {"unresolved", entry},
            };
            tag(root, 0);
            return {root};
        }

        const std::unordered_set<u64_t> removed =
            removed_sources(entities, entry.value("removed", nlohmann::json::array()));

        part_map_t map;
        map.root_source = guid::member(entities[0], "id");
        for (const nlohmann::json& e : entities)
        {
            const u64_t source = guid::member(e, "id");
            map.by_source[source] = &e;
            if (removed.contains(source)) { continue; }

            if (source == map.root_source) { map.to_instance[source] = root_id; }
            else
            {
                const u64_t known = guid::from_json(parts.value(guid::to_string(source), nlohmann::json{}));
                map.to_instance[source] = known != 0 ? known : part_id(root_id, source);
            }
        }

        auto next_kept = [&](const nlohmann::json& e)
        {
            u64_t next = guid::member(e, "next");
            while (next != 0 && removed.contains(next))
            {
                const auto it = map.by_source.find(next);
                next = it != map.by_source.end() ? guid::from_json(it->second->value("next", nlohmann::json{})) : 0;
            }
            return next != 0 ? map.to_instance[next] : 0;
        };

        std::vector<nlohmann::json> states;
        for (const nlohmann::json& e : entities)
        {
            const u64_t source = guid::member(e, "id");
            if (removed.contains(source)) { continue; }

            nlohmann::json state = reference_state(e, map);
            state["id"] = guid::to_json(map.to_instance[source]);

            if (source == map.root_source)
            {
                state["parent"] = entry.value("parent", nlohmann::json{});
                state["next"] = entry.value("next", nlohmann::json{});
                state["prefab"] = entry["prefab"];
                state["removed"] = entry.value("removed", nlohmann::json::array());
            }
            else
            {
                const u64_t parent = guid::member(e, "parent");
                state["parent"] = guid::to_json(parent != 0 ? map.to_instance[parent] : root_id);
                state["next"] = guid::to_json(next_kept(e));
            }

            apply_overrides(state["components"], overrides.value(guid::to_string(source), nlohmann::json::object()));
            tag(state, source);
            states.push_back(std::move(state));
        }
        return states;
    }

    nlohmann::json collapse_instance(const nlohmann::json* prefab_data, std::span<const nlohmann::json> parts)
    {
        const auto root_it =
            std::find_if(parts.begin(), parts.end(), [](const nlohmann::json& p) { return p.contains("prefab"); });
        if (root_it == parts.end()) { return {}; }
        const nlohmann::json& root = *root_it;

        if (root.contains("unresolved") && entities_of(prefab_data).empty())
        {
            nlohmann::json entry = root["unresolved"];
            entry["parent"] = root.value("parent", nlohmann::json{});
            entry["next"] = root.value("next", nlohmann::json{});
            return entry;
        }

        nlohmann::json entry = {
            {"id", root.value("id", nlohmann::json{})},
            {"parent", root.value("parent", nlohmann::json{})},
            {"next", root.value("next", nlohmann::json{})},
            {"prefab", root["prefab"]},
        };

        const part_map_t map = map_parts(prefab_data, parts);
        const nlohmann::json& entities = entities_of(prefab_data);

        nlohmann::json part_ids = nlohmann::json::object();
        nlohmann::json overrides = nlohmann::json::object();
        nlohmann::json removed = nlohmann::json::array();
        for (const nlohmann::json& source : root.value("removed", nlohmann::json::array()))
        {
            const u64_t id = guid::from_json(source);
            if (std::any_of(entities.begin(), entities.end(),
                            [id](const nlohmann::json& e) { return guid::member(e, "id") == id; }))
            {
                removed.push_back(source);
            }
        }
        const std::unordered_set<u64_t> already_removed = removed_sources(entities, removed);

        for (const nlohmann::json& e : entities)
        {
            const u64_t source = guid::member(e, "id");
            if (already_removed.contains(source)) { continue; }

            const auto part = map.by_source.find(source);
            if (part == map.by_source.end())
            {
                // part deleted in the scene, unless its parent went too
                const u64_t parent = guid::member(e, "parent");
                if (parent == 0 || map.by_source.contains(parent)) { removed.push_back(guid::to_json(source)); }
                continue;
            }

            if (source != map.root_source) { part_ids[guid::to_string(source)] = part->second->at("id"); }

            const nlohmann::json diff = diff_components(reference_state(e, map)["components"],
                                                        part->second->value("components", nlohmann::json::object()));
            if (!diff.empty()) { overrides[guid::to_string(source)] = diff; }
        }

        if (!part_ids.empty()) { entry["parts"] = std::move(part_ids); }
        if (!overrides.empty()) { entry["overrides"] = std::move(overrides); }
        if (!removed.empty()) { entry["removed"] = std::move(removed); }
        return entry;
    }

    nlohmann::json collapse(std::span<const nlohmann::json> states, const lookup_t& lookup)
    {
        std::unordered_set<u64_t> roots;
        for (const nlohmann::json& state : states)
        {
            if (is_root_state(state)) { roots.insert(guid::member(state, "id")); }
        }

        nlohmann::json out = nlohmann::json::array();
        std::unordered_map<u64_t, std::vector<nlohmann::json>> groups;
        std::vector<std::pair<std::size_t, u64_t>> slots;
        for (const nlohmann::json& state : states)
        {
            const u64_t id = guid::member(state, "id");
            if (roots.contains(id))
            {
                slots.emplace_back(out.size(), id);
                out.push_back(nullptr);
                groups[id].push_back(state);
                continue;
            }
            if (const u64_t instance = part_instance(state); instance != 0 && roots.contains(instance))
            {
                groups[instance].push_back(state);
                continue;
            }

            nlohmann::json plain = state;
            strip_tags(plain);
            out.push_back(std::move(plain));
        }

        for (const auto& [index, id] : slots)
        {
            const std::vector<nlohmann::json>& parts = groups[id];
            const auto root =
                std::find_if(parts.begin(), parts.end(), [](const nlohmann::json& p) { return p.contains("prefab"); });
            out[index] = collapse_instance(entry_target(*root, lookup), parts);
        }
        return out;
    }

    nlohmann::json new_instance(const nlohmann::json& prefab_data, const nlohmann::json& prefab_ref)
    {
        nlohmann::json entry = {
            {"id",     guid::to_json(guid::generate())},
            {"prefab", prefab_ref                     },
        };

        nlohmann::json parts = nlohmann::json::object();
        const nlohmann::json& entities = entities_of(&prefab_data);
        for (std::size_t i = 1; i < entities.size(); i++)
        {
            parts[guid::to_string(guid::member(entities[i], "id"))] = guid::to_json(guid::generate());
        }
        if (!parts.empty()) { entry["parts"] = std::move(parts); }
        return entry;
    }

    nlohmann::json part_reference(const nlohmann::json* prefab_data, std::span<const nlohmann::json> parts,
                                  u64_t source)
    {
        for (const nlohmann::json& e : entities_of(prefab_data))
        {
            if (guid::member(e, "id") == source)
            {
                return reference_state(e, map_parts(prefab_data, parts))["components"];
            }
        }
        return {};
    }

    nlohmann::json diff_part(const nlohmann::json& reference, const nlohmann::json& part)
    { return diff_components(reference, part.value("components", nlohmann::json::object())); }
} // namespace tau::prefab_data
