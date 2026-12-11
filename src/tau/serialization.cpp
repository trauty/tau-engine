#include "serialization.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene_format.h"
#include "tau/components/prefab.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/guid.h"
#include "tau/guid_json.h"
#include "tau/instantiate.h"
#include "tau/log.h"
#include "tau/prefab_data.h"
#include "tau/reflection.h"
#include "tau/serialization_detail.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include "json/json.hpp"
#include <algorithm>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// whole scenes and entities: world <-> JSON, JSON -> scene_t -> world
namespace tau::serialization
{
    using namespace detail;

    namespace detail
    {
        std::unordered_map<u32_t, pool_type_t> component_types_by_pool(tau::world_t& world)
        {
            using tau::enabled_system::state_e;
            std::unordered_map<u32_t, pool_type_t> by_pool;
            for (auto [meta_id, type] : tau::reflection::resolve(*world.reflection_ctx))
            {
                const tau::reflection::component_ops_t* ops = tau::reflection::component_ops(type);
                if (!ops) { continue; } // not a component
                const u32_t hash = static_cast<u32_t>(type.info().hash());
                for (const state_e state : {state_e::ON, state_e::OFF, state_e::INACTIVE})
                {
                    by_pool.emplace(tau::enabled_system::pool_id(hash, state), pool_type_t{type, ops, state});
                }
            }
            return by_pool;
        }

        nlohmann::json enabled_field(bool enabled)
        {
            return {
                {"ty", static_cast<u8_t>(scene_value_type_e::BOOL)},
                {"v",  enabled                                    }
            };
        }

        std::optional<bool> take_enabled(const std::vector<scene_property_t>& props,
                                         std::vector<scene_property_t>& rest)
        {
            const auto it = std::find_if(props.begin(), props.end(),
                                         [](const scene_property_t& p) { return p.prop_hash == ENABLED_HASH; });
            if (it == props.end()) { return std::nullopt; }
            rest.clear();
            for (const scene_property_t& p : props)
            {
                if (&p != &*it) { rest.push_back(p); }
            }
            return it->type != scene_value_type_e::BOOL || it->pod[0] != 0;
        }
    } // namespace detail

    namespace detail
    {
        std::vector<tau::ecs::entity_t> hierarchy_order(tau::ecs::registry_t& reg)
        {
            std::vector<tau::ecs::entity_t> roots;
            for (tau::ecs::entity_t root = tau::transform_system::first_root(reg); root != tau::ecs::NULL_ENTITY;
                 root = tau::transform_system::next_sibling(reg, root))
            {
                roots.push_back(root);
            }

            // no transform: after the rest, oldest first
            const std::size_t ordered = roots.size();
            for (tau::ecs::entity_t entity : reg.view<tau::ecs::entity_t>())
            {
                if (!reg.all_of<transform_t>(entity)) { roots.push_back(entity); }
            }
            std::reverse(roots.begin() + static_cast<std::ptrdiff_t>(ordered), roots.end());

            std::vector<tau::ecs::entity_t> order;
            std::vector<tau::ecs::entity_t> stack;

            for (tau::ecs::entity_t root : roots)
            {
                stack.push_back(root);
                while (!stack.empty())
                {
                    const tau::ecs::entity_t entity = stack.back();
                    stack.pop_back();
                    order.push_back(entity);

                    const std::size_t first = stack.size();
                    for (tau::ecs::entity_t child = tau::transform_system::first_child(reg, entity);
                         child != tau::ecs::NULL_ENTITY; child = tau::transform_system::next_sibling(reg, child))
                    {
                        stack.push_back(child);
                    }
                    std::reverse(stack.begin() + static_cast<std::ptrdiff_t>(first), stack.end());
                }
            }

            return order;
        }
    } // namespace detail

    namespace
    {
        using pool_types_t = std::unordered_map<u32_t, pool_type_t>;

        nlohmann::json encode_components(tau::world_t& world, tau::ecs::entity_t entity, const entity_refs_t& refs,
                                         const pool_types_t& by_pool)
        {
            nlohmann::json components = nlohmann::json::object();

            for (auto [pool_id, pool] : world.registry.storage())
            {
                if (!pool.contains(entity)) { continue; }

                const auto type_it = by_pool.find(static_cast<u32_t>(pool_id));
                if (type_it == by_pool.end()) { continue; }

                const tau::reflection::type_t type = type_it->second.type;
                tau::reflection::any_t instance = type_it->second.ops->get(world.registry, entity);
                if (!instance) { continue; }

                nlohmann::json fields = encode_fields(type, instance, refs);
                if (type_it->second.state == tau::enabled_system::state_e::OFF)
                {
                    fields[ENABLED_KEY] = enabled_field(false);
                }
                components[tau::reflection::meta_key(type.name(), static_cast<u32_t>(type.alias()))] =
                    std::move(fields);
            }

            return components;
        }

        const nlohmann::json* prefab_data_of(const tau::ecs::registry_t& reg, tau::ecs::entity_t root,
                                             const tau::prefab_data::lookup_t& lookup)
        {
            const prefab_instance_t* instance = reg.try_get<prefab_instance_t>(root);
            return instance ? tau::prefab_data::lookup_asset(lookup, instance->prefab) : nullptr;
        }

        void add_unresolved(const tau::ecs::registry_t& reg, tau::ecs::entity_t entity, nlohmann::json& components);
        nlohmann::json entity_state(tau::world_t& world, tau::ecs::entity_t entity, const pool_types_t& by_pool);

        nlohmann::json collapse_instance(tau::world_t& world, tau::ecs::entity_t root,
                                         std::span<const tau::ecs::entity_t> parts,
                                         const tau::prefab_data::lookup_t& lookup, const pool_types_t& by_pool)
        {
            std::vector<nlohmann::json> states;
            states.reserve(parts.size());
            for (const tau::ecs::entity_t part : parts) { states.push_back(entity_state(world, part, by_pool)); }
            return tau::prefab_data::collapse_instance(prefab_data_of(world.registry, root, lookup), states);
        }
    } // namespace

    nlohmann::json serialize_scene(tau::world_t& world)
    {
        nlohmann::json scene_data;
        scene_data["entities"] = nlohmann::json::array();

        const std::unordered_map<u32_t, pool_type_t> by_pool = component_types_by_pool(world);

        const std::vector<tau::ecs::entity_t> entities = hierarchy_order(world.registry);
        for (tau::ecs::entity_t entity : entities) { tau::guid_system::ensure(world.registry, entity); }

        const tau::prefab_data::lookup_t lookup = tau::prefab_data::asset_lookup();
        // without the prefabs' sources (a game) instances stay plain entities
        const bool collapse = tau::assets::keeps_sources();
        std::unordered_map<u64_t, std::vector<tau::ecs::entity_t>> parts_of;
        if (collapse)
        {
            for (auto [entity, part] : world.registry.view<prefab_part_t>().each())
            {
                parts_of[part.instance].push_back(entity);
            }
        }
        std::unordered_map<tau::ecs::entity_t, std::size_t> slots;
        for (tau::ecs::entity_t entity : entities)
        {
            // instance = one entry at its root
            if (const prefab_part_t* part = collapse ? world.registry.try_get<prefab_part_t>(entity) : nullptr)
            {
                const tau::ecs::entity_t root = tau::guid_system::find(world.registry, part->instance);
                if (root != tau::ecs::NULL_ENTITY && world.registry.all_of<prefab_instance_t>(root))
                {
                    if (root == entity)
                    {
                        scene_data["entities"].push_back(
                            collapse_instance(world, root, parts_of[part->instance], lookup, by_pool));
                    }
                    continue;
                }
            }

            nlohmann::json entity_json;
            entity_json["id"] = guid::to_json(tau::guid_system::of(world.registry, entity));

            if (const tau::ecs::entity_t parent = tau::transform_system::parent(world.registry, entity);
                parent != tau::ecs::NULL_ENTITY)
            {
                entity_json["parent"] = guid::to_json(tau::guid_system::of(world.registry, parent));
            }

            entity_json["components"] = nlohmann::json::object();

            slots.emplace(entity, scene_data["entities"].size());
            scene_data["entities"].push_back(std::move(entity_json));
        }

        const entity_refs_t refs{.reg = &world.registry};

        for (auto [pool_id, pool] : world.registry.storage())
        {
            const auto type_it = by_pool.find(static_cast<u32_t>(pool_id));
            if (type_it == by_pool.end()) { continue; }

            const tau::reflection::type_t type = type_it->second.type;
            const bool off = type_it->second.state == tau::enabled_system::state_e::OFF;
            const tau::reflection::component_ops_t* ops = type_it->second.ops;
            const std::string type_key = tau::reflection::meta_key(type.name(), static_cast<u32_t>(type.alias()));
            const std::vector<tau::reflection::field_t> type_fields = tau::reflection::fields_of(type, false);

            for (tau::ecs::entity_t entity : pool)
            {
                const auto slot_it = slots.find(entity);
                if (slot_it == slots.end()) { continue; }

                tau::reflection::any_t instance = ops->get(world.registry, entity);
                if (!instance) { continue; }

                nlohmann::json fields = encode_fields(type, type_fields, instance, refs);
                if (off) { fields[ENABLED_KEY] = enabled_field(false); }
                scene_data["entities"][slot_it->second]["components"][type_key] = std::move(fields);
            }
        }

        for (const auto& [entity, slot] : slots)
        {
            add_unresolved(world.registry, entity, scene_data["entities"][slot]["components"]);
        }

        return scene_data;
    }

    namespace
    {
        scene_entity_t parse_entity(const nlohmann::json& entity_json)
        {
            scene_entity_t out_entity;
            out_entity.id = guid::from_json(entity_json.value("id", nlohmann::json{}));

            const nlohmann::json parent = entity_json.value("parent", nlohmann::json{});
            out_entity.parent = (parent.is_number_integer() && parent.get<i64_t>() >= 0) ? parent.get<u64_t>() + 1
                                                                                         : guid::from_json(parent);

            const nlohmann::json components = entity_json.value("components", nlohmann::json::object());
            for (const auto& [saved_key, props_json] : components.items())
            {
                // saved before its type was renamed
                const std::optional<std::string> renamed = tau::reflection::renamed_key(saved_key);
                const std::string& type_key = renamed ? *renamed : saved_key;
                scene_component_t& out_comp = out_entity.components.emplace_back();
                out_comp.type_hash = key_to_hash(type_key);
                if (!is_numeric_key(type_key)) { out_comp.type_name = type_key; }
                out_comp.source_json = props_json.dump();

                for (const auto& [prop_key, val] : props_json.items())
                {
                    scene_property_t prop;
                    prop.prop_hash = key_to_hash(prop_key);
                    if (!is_numeric_key(prop_key)) { prop.prop_name = prop_key; }

                    if (parse_value(val, prop_key, prop)) { out_comp.properties.push_back(std::move(prop)); }
                }
            }

            if (const auto part = entity_json.find("prefab_part"); part != entity_json.end() && part->is_object())
            {
                out_entity.prefab.instance = guid::from_json(part->value("instance", nlohmann::json{}));
                out_entity.prefab.source = guid::from_json(part->value("source", nlohmann::json{}));
            }
            if (const auto ref = entity_json.find("prefab"); ref != entity_json.end() && ref->is_object())
            {
                out_entity.prefab.root = true;
                out_entity.prefab.guid = ref_guid(*ref);
                out_entity.prefab.path = ref->value("p", std::string{});
                for (const nlohmann::json& source : entity_json.value("removed", nlohmann::json::array()))
                {
                    out_entity.prefab.removed.push_back(guid::from_json(source));
                }
                if (entity_json.contains("unresolved"))
                {
                    out_entity.prefab.unresolved = entity_json["unresolved"].dump();
                }
            }

            return out_entity;
        }
    } // namespace

    namespace
    {
        nlohmann::json entity_state(tau::world_t& world, tau::ecs::entity_t entity, const pool_types_t& by_pool)
        {
            const entity_refs_t refs{.reg = &world.registry};

            nlohmann::json entity_json;
            entity_json["id"] = guid::to_json(tau::guid_system::ensure(world.registry, entity));

            if (world.registry.all_of<transform_t>(entity))
            {
                entity_json["parent"] =
                    guid::to_json(refs.encode(tau::transform_system::parent(world.registry, entity)));
                entity_json["next"] =
                    guid::to_json(refs.encode(tau::transform_system::next_sibling(world.registry, entity)));
            }

            entity_json["components"] = encode_components(world, entity, refs, by_pool);
            add_unresolved(world.registry, entity, entity_json["components"]);

            if (const prefab_part_t* part = world.registry.try_get<prefab_part_t>(entity))
            {
                entity_json["prefab_part"] = {
                    {"instance", guid::to_json(part->instance)},
                    {"source",   guid::to_json(part->source)  }
                };
            }
            if (const prefab_instance_t* instance = world.registry.try_get<prefab_instance_t>(entity))
            {
                if (!instance->unresolved.empty())
                {
                    entity_json["unresolved"] = nlohmann::json::parse(instance->unresolved, nullptr, false);
                    entity_json["prefab"] = entity_json["unresolved"].value("prefab", nlohmann::json::object());
                }
                else
                {
                    entity_json["prefab"] = asset_ref(instance->prefab);
                }

                nlohmann::json removed = nlohmann::json::array();
                for (const u64_t source : instance->removed) { removed.push_back(guid::to_json(source)); }
                entity_json["removed"] = std::move(removed);
            }
            return entity_json;
        }
    } // namespace

    nlohmann::json serialize_entity(tau::world_t& world, tau::ecs::entity_t entity)
    { return entity_state(world, entity, component_types_by_pool(world)); }

    std::vector<nlohmann::json> serialize_entities(tau::world_t& world, std::span<const tau::ecs::entity_t> entities)
    {
        const pool_types_t by_pool = component_types_by_pool(world);
        std::vector<nlohmann::json> states;
        states.reserve(entities.size());
        for (const tau::ecs::entity_t entity : entities) { states.push_back(entity_state(world, entity, by_pool)); }
        return states;
    }

    namespace
    {
        using json = nlohmann::json;

        bool is_id(const json& v) { return v.is_null() || v.is_string(); }
        // or an index into the file's entities (hand written scenes)
        bool is_link(const json& v) { return is_id(v) || v.is_number_integer(); }
        bool is_object(const json& v) { return v.is_object(); }
        bool is_id_list(const json& v) { return v.is_array() && std::all_of(v.begin(), v.end(), is_id); }

        bool is_ref(const json& v)
        {
            if (!v.is_object()) { return false; }
            const auto strings = [&v](const char* key) { return !v.contains(key) || v[key].is_string(); };
            return strings("t") && strings("g") && strings("p");
        }

        bool is_part_tag(const json& v)
        { return v.is_object() && is_id(v.value("instance", json{})) && is_id(v.value("source", json{})); }

        bool is_parts(const json& v) { return v.is_object() && std::all_of(v.begin(), v.end(), is_id); }

        bool is_overrides(const json& v)
        {
            const auto one = [](const json& o)
            {
                const json components = o.is_object() ? o.value("components", json::object()) : json{};
                const json removed = o.is_object() ? o.value("removed", json::array()) : json{};
                return components.is_object() && std::all_of(components.begin(), components.end(), is_object) &&
                       removed.is_array() &&
                       std::all_of(removed.begin(), removed.end(), [](const json& r) { return r.is_string(); });
            };
            return v.is_object() && std::all_of(v.begin(), v.end(), one);
        }

        struct member_rule_t
        {
            const char* key;
            bool (*ok)(const json&);
        };

        constexpr member_rule_t MEMBER_RULES[] = {
            {"id",          is_id       },
            {"parent",      is_link     },
            {"next",        is_link     },
            {"components",  is_object   },
            {"prefab",      is_ref      },
            {"prefab_part", is_part_tag },
            {"removed",     is_id_list  },
            {"parts",       is_parts    },
            {"overrides",   is_overrides},
            {"unresolved",  is_object   },
        };
    } // namespace

    namespace
    {
        void rename_keys(nlohmann::json& components)
        {
            if (!components.is_object()) { return; }
            std::vector<std::pair<std::string, std::string>> renames;
            for (const auto& [key, value] : components.items())
            {
                if (std::optional<std::string> to = tau::reflection::renamed_key(key))
                {
                    renames.emplace_back(key, *to);
                }
            }
            for (auto& [from, to] : renames)
            {
                if (!components.contains(to)) { components[to] = std::move(components[from]); }
                components.erase(from);
            }
        }

        // the keys the types' migrations changed
        void migrate_components(nlohmann::json& components, std::vector<std::string>& migrated)
        {
            if (!components.is_object()) { return; }
            std::vector<std::string> keys;
            for (const auto& [key, value] : components.items()) { keys.push_back(key); }
            // a migration may add components: the keys as saved
            for (const std::string& key : keys)
            {
                const tau::reflection::migrate_fn_t fn = tau::reflection::migration_of(key);
                const auto own = components.find(key);
                if (fn == nullptr || own == components.end() || !own->is_object() || !fn(&*own, &components))
                {
                    continue;
                }
                if (std::ranges::find(migrated, key) == migrated.end()) { migrated.push_back(key); }
            }
        }

        void rename_and_migrate(nlohmann::json& components, std::vector<std::string>& migrated)
        {
            rename_keys(components);
            migrate_components(components, migrated);
        }
    } // namespace

    void migrate_entities(nlohmann::json& doc, std::string_view source)
    {
        const auto entities = doc.find("entities");
        if (entities == doc.end() || !entities->is_array()) { return; }
        std::vector<std::string> migrated;
        for (nlohmann::json& entity : *entities)
        {
            if (!entity.is_object()) { continue; }
            if (const auto components = entity.find("components"); components != entity.end())
            {
                rename_and_migrate(*components, migrated);
            }
            // an instance's changes per prefab part: its components and the keys it removed
            const auto overrides = entity.find("overrides");
            if (overrides == entity.end() || !overrides->is_object()) { continue; }
            for (nlohmann::json& part : *overrides)
            {
                if (!part.is_object()) { continue; }
                if (const auto components = part.find("components"); components != part.end())
                {
                    rename_and_migrate(*components, migrated);
                }
                const auto removed = part.find("removed");
                if (removed == part.end() || !removed->is_array()) { continue; }
                for (nlohmann::json& key : *removed)
                {
                    if (!key.is_string()) { continue; }
                    if (std::optional<std::string> to = tau::reflection::renamed_key(key.get<std::string>()))
                    {
                        key = *to;
                    }
                }
            }
        }
        if (migrated.empty()) { return; }
        std::string keys;
        for (const std::string& key : migrated) { keys += (keys.empty() ? "" : ", ") + key; }
        TAU_LOG_INFO("SCENE", "{}: {} saved in an earlier shape, migrated as read (a save writes the current one)", source,
                     keys);
    }

    bool check_entities(nlohmann::json& doc, std::string_view source)
    {
        if (!doc.is_object())
        {
            TAU_LOG_ERROR("SCENE", "{} is not a JSON object", source);
            return false;
        }

        const auto entities = doc.find("entities");
        if (entities == doc.end()) { return true; }
        if (!entities->is_array())
        {
            TAU_LOG_WARN("SCENE", "{}: \"entities\" is not a list, read as none", source);
            *entities = json::array();
            return true;
        }

        std::size_t index = 0;
        for (auto it = entities->begin(); it != entities->end(); index++)
        {
            if (!it->is_object())
            {
                TAU_LOG_WARN("SCENE", "{}: entity {} is not an object, dropped", source, index);
                it = entities->erase(it);
                continue;
            }

            for (const member_rule_t& rule : MEMBER_RULES)
            {
                const auto member = it->find(rule.key);
                if (member == it->end() || rule.ok(*member)) { continue; }

                TAU_LOG_WARN("SCENE", "{}: entity {} has a malformed \"{}\" ({}), dropped", source, index, rule.key,
                             member->type_name());
                it->erase(member);
            }

            // one bad component goes, not all of them
            if (const auto components = it->find("components"); components != it->end())
            {
                for (auto c = components->begin(); c != components->end();)
                {
                    if (c->is_object())
                    {
                        c++;
                        continue;
                    }
                    TAU_LOG_WARN("SCENE", "{}: entity {} has a malformed component \"{}\", dropped", source, index,
                                 c.key());
                    c = components->erase(c);
                }
            }
            it++;
        }
        migrate_entities(doc, source);
        return true;
    }

    scene_t scene_from_json(const nlohmann::json& scene_data)
    {
        scene_t scene;

        if (!scene_data.contains("entities")) { return scene; }

        for (const nlohmann::json& entity_json : scene_data["entities"])
        {
            scene.entities.push_back(parse_entity(entity_json));
        }

        const bool has_ids = std::any_of(scene.entities.begin(), scene.entities.end(),
                                         [](const scene_entity_t& entity) { return entity.id != 0; });
        scene.generated_ids = !has_ids && !scene.entities.empty();
        for (std::size_t i = 0; i < scene.entities.size(); i++)
        {
            if (scene.generated_ids) { scene.entities[i].id = i + 1; }
            for (scene_component_t& comp : scene.entities[i].components)
            {
                adopt_index_refs(comp.properties, scene.generated_ids);
            }
        }

        return scene;
    }

    namespace
    {
        // each component type's saved fields, classified once per load
        struct field_cache_t
        {
            std::unordered_map<entt::id_type, std::vector<tau::reflection::field_t>> by_type;

            std::span<const tau::reflection::field_t> of(const tau::reflection::type_t& type)
            {
                auto [it, added] = by_type.try_emplace(type.info().hash());
                if (added) { it->second = tau::reflection::fields_of(type, false); }
                return it->second;
            }
        };

        void apply_scene_entity(tau::world_t& world, tau::ecs::entity_t entity, const scene_entity_t& scene_entity,
                                const entity_refs_t& refs, field_cache_t& field_cache)
        {
            nlohmann::json unresolved = nlohmann::json::object();
            nlohmann::json unknown_fields = nlohmann::json::object();
            for (const scene_component_t& comp : scene_entity.components)
            {
                tau::reflection::type_t type = tau::reflection::resolve(*world.reflection_ctx, comp.type_hash);

                if (!type)
                {
                    const std::string key = describe_key(comp.type_name, comp.type_hash);
                    if (comp.source_json.empty())
                    {
                        TAU_LOG_WARN("SCENE", "Unknown component '{}', dropped from entity", key);
                        continue;
                    }

                    if (first_warning(key))
                    {
                        TAU_LOG_WARN("SCENE", "Unknown component '{}', kept as saved until its type is registered",
                                     key);
                    }
                    unresolved[key] = nlohmann::json::parse(comp.source_json, nullptr, false);
                    continue;
                }

                const tau::reflection::component_ops_t* ops = tau::reflection::component_ops(type);
                if (!ops) { continue; }

                tau::reflection::any_t instance = ops->get(world.registry, entity);

                // only if missing: replacing resets e.g. transform links
                if (!instance)
                {
                    ops->add(world.registry, entity);
                    instance = ops->get(world.registry, entity);
                }
                if (!instance) { continue; }

                std::vector<scene_property_t> rest;
                const std::optional<bool> flag = take_enabled(comp.properties, rest);
                const std::vector<scene_property_t>& props = flag ? rest : comp.properties;

                std::vector<std::string> unknown;
                apply_fields(*world.reflection_ctx, instance, type, field_cache.of(type), props, refs,
                             describe_key(comp.type_name, comp.type_hash),
                             comp.source_json.empty() ? nullptr : &unknown);
                if (!unknown.empty())
                {
                    const nlohmann::json saved = nlohmann::json::parse(comp.source_json, nullptr, false);
                    nlohmann::json kept = nlohmann::json::object();
                    for (const std::string& key : unknown)
                    {
                        if (saved.is_object() && saved.contains(key)) { kept[key] = saved[key]; }
                    }
                    if (!kept.empty())
                    {
                        unknown_fields[tau::reflection::meta_key(type.name(), static_cast<u32_t>(type.alias()))] = kept;
                    }
                }

                if (tau::reflection::func_t on_changed = type.func("on_changed"_h); on_changed)
                {
                    on_changed.invoke({}, tau::reflection::forward_as_meta(world.registry), entity);
                }

                // after the fields: the move takes the component out from under `instance`; a load or an undo
                // is outside any view
                ops->set_enabled(world.registry, entity, flag.value_or(true));
            }

            if (unresolved.empty() && unknown_fields.empty())
            {
                world.registry.remove<unresolved_components_t>(entity);
            }
            else
            {
                world.registry.emplace_or_replace<unresolved_components_t>(entity, unresolved.dump(),
                                                                           unknown_fields.dump());
            }
        }

        // written next to the reflected ones, a reflected one of the same key wins
        void add_unresolved(const tau::ecs::registry_t& reg, tau::ecs::entity_t entity, nlohmann::json& components)
        {
            const unresolved_components_t* kept = reg.try_get<unresolved_components_t>(entity);
            if (!kept) { return; }

            const nlohmann::json saved = nlohmann::json::parse(kept->json, nullptr, false);
            if (saved.is_object())
            {
                for (const auto& [key, fields] : saved.items())
                {
                    if (!components.contains(key)) { components[key] = fields; }
                }
            }

            const nlohmann::json unknown = nlohmann::json::parse(kept->fields, nullptr, false);
            if (!unknown.is_object()) { return; }
            for (const auto& [key, fields] : unknown.items())
            {
                const auto component = components.find(key);
                if (component == components.end() || !component->is_object() || !fields.is_object()) { continue; }
                for (const auto& [field, value] : fields.items())
                {
                    if (!component->contains(field)) { (*component)[field] = value; }
                }
            }
        }
    } // namespace

    namespace
    {
        void apply_prefab_tags(tau::world_t& world, tau::ecs::entity_t entity, const scene_entity_t& scene_entity)
        {
            tau::ecs::registry_t& reg = world.registry;

            if (scene_entity.prefab.instance != 0)
            {
                reg.emplace_or_replace<prefab_part_t>(
                    entity, prefab_part_t{scene_entity.prefab.instance, scene_entity.prefab.source});
            }
            else
            {
                reg.remove<prefab_part_t>(entity);
            }

            if (!scene_entity.prefab.root)
            {
                reg.remove<prefab_instance_t>(entity);
                return;
            }

            prefab_instance_t instance;
            instance.removed = scene_entity.prefab.removed;
            instance.unresolved = scene_entity.prefab.unresolved;

            const std::string ref = tau::assets::resolve(scene_entity.prefab.guid, scene_entity.prefab.path);
            if (!ref.empty()) { instance.prefab = tau::assets::load<prefab_t>(ref); }

            reg.emplace_or_replace<prefab_instance_t>(entity, std::move(instance));
        }
    } // namespace

    std::vector<tau::ecs::entity_t> instantiate_scene(tau::world_t& world, const scene_t& scene)
    {
        const tau::instantiate::prepared_t prepared =
            tau::instantiate::prepare(*world.reflection_ctx, scene, "the scene");
        std::vector<u64_t> guids;
        tau::instantiate::scene_guids(world, prepared, guids);
        std::vector<tau::ecs::entity_t> created;
        tau::instantiate::commit(world, prepared, {}, guids, created);
        return created;
    }

    std::vector<tau::ecs::entity_t> deserialize_scene(tau::world_t& world, const nlohmann::json& scene_data)
    {
        return instantiate_scene(
            world, scene_from_json(tau::prefab_data::expand(scene_data, tau::prefab_data::asset_lookup())));
    }

    void apply_entities(tau::world_t& world, std::span<const entity_state_t> states)
    {
        tau::ecs::registry_t& reg = world.registry;

        std::unordered_map<u64_t, tau::ecs::entity_t> by_guid;
        for (const entity_state_t& s : states)
        {
            if (!s.state) { continue; }

            tau::ecs::entity_t entity = tau::guid_system::find(reg, s.guid);
            if (entity == tau::ecs::NULL_ENTITY)
            {
                entity = reg.create();
                tau::guid_system::assign(reg, entity, s.guid);
            }
            by_guid.emplace(s.guid, entity);
        }

        const entity_refs_t refs{.reg = &reg, .by_file_id = &by_guid, .search_world = true};
        const std::unordered_map<u32_t, pool_type_t> by_pool = component_types_by_pool(world);

        std::vector<const tau::reflection::component_ops_t*> extra;
        field_cache_t field_cache;
        for (const entity_state_t& s : states)
        {
            if (!s.state) { continue; }

            const tau::ecs::entity_t entity = by_guid.at(s.guid);
            const scene_entity_t parsed = parse_entity(*s.state);

            // in place: drop components the state lacks
            extra.clear();
            for (auto [pool_id, pool] : reg.storage())
            {
                const auto type_it = by_pool.find(static_cast<u32_t>(pool_id));
                if (type_it == by_pool.end() || !pool.contains(entity)) { continue; }

                const u32_t type_hash = static_cast<u32_t>(type_it->second.type.alias());
                if (std::none_of(parsed.components.begin(), parsed.components.end(),
                                 [type_hash](const scene_component_t& c) { return c.type_hash == type_hash; }))
                {
                    extra.push_back(type_it->second.ops);
                }
            }
            for (const tau::reflection::component_ops_t* ops : extra) { ops->remove(reg, entity); }

            apply_scene_entity(world, entity, parsed, refs, field_cache);
            apply_prefab_tags(world, entity, parsed);
        }

        auto place = [&](const entity_state_t& s)
        {
            const tau::ecs::entity_t entity = by_guid.at(s.guid);
            if (!reg.all_of<transform_t>(entity)) { return; }

            tau::ecs::entity_t parent = refs.decode(guid::from_json(s.state->value("parent", nlohmann::json{})));
            if (parent != tau::ecs::NULL_ENTITY && !reg.all_of<transform_t>(parent)) { parent = tau::ecs::NULL_ENTITY; }
            const tau::ecs::entity_t next = refs.decode(guid::from_json(s.state->value("next", nlohmann::json{})));

            if (tau::transform_system::parent(reg, entity) == parent &&
                tau::transform_system::next_sibling(reg, entity) == next)
            {
                return;
            }
            tau::transform_system::set_parent(reg, entity, parent, next);
        };

        // placed before its next sibling, which goes first if in the batch
        std::vector<const entity_state_t*> unplaced;
        std::unordered_set<u64_t> unplaced_guids;
        for (const entity_state_t& s : states)
        {
            if (!s.state) { continue; }
            unplaced.push_back(&s);
            unplaced_guids.insert(s.guid);
        }

        bool stuck = false;
        while (!unplaced.empty())
        {
            bool progressed = false;
            for (auto it = unplaced.begin(); it != unplaced.end();)
            {
                const u64_t next = guid::from_json((*it)->state->value("next", nlohmann::json{}));
                if (!stuck && next != 0 && unplaced_guids.contains(next))
                {
                    ++it;
                    continue;
                }

                place(**it);
                unplaced_guids.erase((*it)->guid);
                it = unplaced.erase(it);
                progressed = true;
            }
            // cycle: place the rest as they come
            if (!progressed) { stuck = true; }
        }

        // each with whatever is below it, one batch
        std::vector<tau::ecs::entity_t> doomed;
        for (const entity_state_t& s : states)
        {
            if (!s.state) { doomed.push_back(tau::guid_system::find(reg, s.guid)); }
        }
        tau::transform_system::destroy(reg, doomed);
        tau::enabled_system::refresh(world);
    }
} // namespace tau::serialization
