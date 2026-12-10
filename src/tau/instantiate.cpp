#include "instantiate.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/components/enabled.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/guid.h"
#include "tau/log.h"
#include "tau/reflection_visit.h"
#include "tau/serialization_detail.h"
#include "tau/systems/enabled.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include "json/json.hpp"
#include <algorithm>
#include <optional>
#include <unordered_map>

namespace tau::instantiate
{
    namespace
    {
        using reflection::field_t;
        using reflection::type_t;
        using reflection::value_class_t;
        using reflection::value_kind_e;

        // a value of the type holds an entity somewhere; visiting guards against a struct listing itself
        bool holds_entities(const type_t& type, value_class_t c, std::vector<entt::id_type>& visiting)
        {
            switch (c.kind)
            {
            case value_kind_e::ENTITY: return true;
            case value_kind_e::LIST:
            {
                reflection::any_t probe = type.construct();
                if (!probe) { return false; }
                const type_t element = probe.as_sequence_container().value_type();
                return holds_entities(element, reflection::classify(element, nullptr), visiting);
            }
            case value_kind_e::STRUCT:
            {
                const entt::id_type hash = type.info().hash();
                if (std::find(visiting.begin(), visiting.end(), hash) != visiting.end()) { return false; }
                visiting.push_back(hash);
                bool holds = false;
                for (const field_t& field : reflection::fields_of(type, false))
                {
                    holds = holds || holds_entities(field.type, field.value, visiting);
                }
                visiting.pop_back();
                return holds;
            }
            default: return false;
            }
        }

        std::vector<field_t> entity_fields_of(const type_t& type)
        {
            std::vector<field_t> out;
            std::vector<entt::id_type> visiting{type.info().hash()};
            for (const field_t& field : reflection::fields_of(type, false))
            {
                if (holds_entities(field.type, field.value, visiting)) { out.push_back(field); }
            }
            return out;
        }

        // the struct types below the fields that hold entities, each once
        void add_struct_fields(prepared_t& out, const std::vector<field_t>& fields)
        {
            for (const field_t& field : fields)
            {
                type_t type = field.type;
                value_class_t c = field.value;
                if (c.kind == value_kind_e::LIST)
                {
                    reflection::any_t probe = type.construct();
                    if (!probe) { continue; }
                    type = probe.as_sequence_container().value_type();
                    c = reflection::classify(type, nullptr);
                }
                if (c.kind != value_kind_e::STRUCT) { continue; }

                const entt::id_type hash = type.info().hash();
                const auto known = [hash](const auto& entry) { return entry.first == hash; };
                if (std::any_of(out.struct_entity_fields.begin(), out.struct_entity_fields.end(), known)) { continue; }
                out.struct_entity_fields.emplace_back(hash, entity_fields_of(type));
                add_struct_fields(out, std::vector<field_t>(out.struct_entity_fields.back().second));
            }
        }

        struct remap_t
        {
            const prepared_t& prepared;
            std::span<const ecs::entity_t> created;

            void value(const type_t& type, value_class_t c, reflection::any_t& value) const
            {
                switch (c.kind)
                {
                case value_kind_e::ENTITY:
                    if (void* data = reflection::mutable_value_data(value))
                    {
                        ecs::entity_t& entity = *static_cast<ecs::entity_t*>(data);
                        const u32_t index = static_cast<u32_t>(entity);
                        entity = index < created.size() ? created[index] : ecs::NULL_ENTITY;
                    }
                    return;
                case value_kind_e::LIST:
                {
                    auto list = value.as_sequence_container();
                    const type_t element_type = list.value_type();
                    const value_class_t element_class = reflection::classify(element_type, nullptr);
                    for (reflection::any_t element : list) { this->value(element_type, element_class, element); }
                    return;
                }
                case value_kind_e::STRUCT:
                {
                    const entt::id_type hash = type.info().hash();
                    for (const auto& [struct_hash, fields] : prepared.struct_entity_fields)
                    {
                        if (struct_hash == hash) { this->fields(fields, value); }
                    }
                    return;
                }
                default: return;
                }
            }

            void fields(std::span<const field_t> fields, reflection::any_t& object) const
            {
                for (const field_t& field : fields)
                {
                    reflection::any_t value = field.data.get(object);
                    this->value(field.type, field.value, value);
                    field.data.set(object, value);
                }
            }
        };
    } // namespace

    prepared_t prepare(const reflection::ctx_t& ctx, const scene_t& scene, std::string_view owner,
                       const std::atomic<bool>* cancel)
    {
        using namespace serialization::detail;

        prepared_t out;
        out.ctx = &ctx;
        out.generated_ids = scene.generated_ids;
        const std::size_t count = scene.entities.size();

        // an entity field decodes to the index of the entity it names
        std::unordered_map<u64_t, ecs::entity_t> by_id;
        for (std::size_t i = 0; i < count; i++)
        {
            by_id.emplace(scene.entities[i].id, static_cast<ecs::entity_t>(static_cast<u32_t>(i)));
        }
        const entity_refs_t refs{.by_file_id = &by_id};

        const entt::id_type transform_hash = entt::type_hash<transform_t>::value();
        const entt::id_type disabled_hash = entt::type_hash<disabled_t>::value();
        std::unordered_map<entt::id_type, std::size_t> block_of;
        std::vector<std::vector<field_t>> block_fields;
        std::vector<scene_property_t> rest;
        std::vector<std::string> unknown;

        out.entities.resize(count);
        for (std::size_t i = 0; i < count; i++)
        {
            if (cancel && cancel->load(std::memory_order_relaxed)) { return {}; }

            const scene_entity_t& scene_entity = scene.entities[i];
            entity_t& entity = out.entities[i];
            entity.id = scene_entity.id;

            nlohmann::json unresolved = nlohmann::json::object();
            nlohmann::json unknown_fields = nlohmann::json::object();
            for (const scene_component_t& comp : scene_entity.components)
            {
                const type_t type = reflection::resolve(ctx, comp.type_hash);
                const std::string key = describe_key(comp.type_name, comp.type_hash);
                if (!type)
                {
                    if (comp.source_json.empty())
                    {
                        TAU_LOG_WARN("SCENE", "Unknown component '{}' in {}, dropped", key, owner);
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

                const reflection::component_ops_t* ops = reflection::component_ops(type);
                if (!ops) { continue; }

                const entt::id_type hash = type.info().hash();
                auto [slot, added] = block_of.try_emplace(hash, out.blocks.size());
                if (added)
                {
                    block_t& block = out.blocks.emplace_back();
                    block.type = type;
                    block.ops = ops;
                    block.on_changed = type.func("on_changed"_h);
                    block.entity_fields = entity_fields_of(type);
                    add_struct_fields(out, block.entity_fields);
                    block_fields.push_back(reflection::fields_of(type, false));
                }
                block_t& block = out.blocks[slot->second];

                reflection::any_t value = type.construct();
                if (!value)
                {
                    TAU_LOG_WARN("SCENE", "Component '{}' in {} cannot be made, dropped", key, owner);
                    continue;
                }

                const std::optional<bool> flag = take_enabled(comp.properties, rest);
                unknown.clear();
                apply_fields(ctx, value, type, block_fields[slot->second], flag ? rest : comp.properties, refs, key,
                             comp.source_json.empty() ? nullptr : &unknown);
                if (!unknown.empty())
                {
                    const nlohmann::json saved = nlohmann::json::parse(comp.source_json, nullptr, false);
                    nlohmann::json kept = nlohmann::json::object();
                    for (const std::string& field : unknown)
                    {
                        if (saved.is_object() && saved.contains(field)) { kept[field] = saved[field]; }
                    }
                    if (!kept.empty())
                    {
                        unknown_fields[reflection::meta_key(type.name(), static_cast<u32_t>(type.alias()))] = kept;
                    }
                }

                block.entities.push_back(static_cast<u32_t>(i));
                block.off.push_back(flag.has_value() && !*flag);
                block.values.push_back(std::move(value));
                entity.transform = entity.transform || hash == transform_hash;
                entity.off = entity.off || hash == disabled_hash;
            }

            if (!unresolved.empty() || !unknown_fields.empty())
            {
                entity.unresolved = unresolved.dump();
                entity.unknown_fields = unknown_fields.dump();
            }

            const scene_prefab_t& tags = scene_entity.prefab;
            if (tags.instance != 0)
            {
                entity.prefab_part = true;
                entity.prefab_instance = tags.instance;
                entity.prefab_source = tags.source;
                if (const auto root = by_id.find(tags.instance); root != by_id.end())
                {
                    entity.prefab_root = static_cast<i32>(static_cast<u32_t>(root->second));
                }
            }
            if (tags.root)
            {
                instance_t& instance = out.instances.emplace_back();
                instance.entity = static_cast<u32_t>(i);
                instance.value.removed = tags.removed;
                instance.value.unresolved = tags.unresolved;
                const std::string ref = assets::resolve(tags.guid, tags.path);
                if (!ref.empty()) { instance.value.prefab = assets::load<prefab_t>(ref); }
            }
        }

        for (std::size_t i = 0; i < count; i++)
        {
            const u64_t parent_id = scene.entities[i].parent;
            if (parent_id == 0) { continue; }

            const auto parent = by_id.find(parent_id);
            const i32 index = parent != by_id.end() ? static_cast<i32>(static_cast<u32_t>(parent->second)) : -1;
            if (index < 0 || !out.entities[i].transform || !out.entities[static_cast<std::size_t>(index)].transform)
            {
                // a part without a transform sits outside the hierarchy on purpose
                if (out.entities[i].transform)
                {
                    TAU_LOG_WARN("SCENE", "Entity {} of {} has an invalid parent, left without one", i, owner);
                }
                continue;
            }
            out.entities[i].parent = index;
        }

        // a parent loop: each entity in it loses its link
        for (std::size_t i = 0; i < count; i++)
        {
            std::size_t steps = 0;
            for (i32 at = out.entities[i].parent; at >= 0 && steps <= count; at = out.entities[at].parent) { steps++; }
            if (steps > count)
            {
                TAU_LOG_WARN("SCENE", "Entity {} of {} is its own ancestor, left without a parent", i, owner);
                out.entities[i].parent = -1;
            }
        }
        return out;
    }

    void scene_guids(const world_t& world, const prepared_t& prepared, std::vector<u64_t>& out)
    {
        out.resize(prepared.entities.size());
        for (std::size_t i = 0; i < prepared.entities.size(); i++)
        {
            const u64_t id = prepared.entities[i].id;
            const bool fresh =
                prepared.generated_ids || id == 0 || guid_system::find(world.registry, id) != ecs::NULL_ENTITY;
            out[i] = fresh ? guid::generate() : id;
        }
    }

    void commit(world_t& world, const prepared_t& prepared, const commit_desc_t& desc, std::span<const u64_t> guids,
                std::vector<ecs::entity_t>& created)
    {
        ecs::registry_t& reg = world.registry;
        const std::size_t count = prepared.entities.size();
        created.resize(count);
        reg.create(created.begin(), created.end());
        for (std::size_t i = 0; i < count; i++) { guid_system::assign(reg, created[i], guids[i]); }

        const bool link_to_parent =
            desc.parent != ecs::NULL_ENTITY && reg.valid(desc.parent) && reg.all_of<transform_t>(desc.parent);
        const bool parent_inactive = link_to_parent && enabled_system::inactive(reg, desc.parent);

        // each entity's state from its parent's and its flag, placed now: nothing moves at the stage's end
        // 0 not known yet, 1 active, 2 inactive
        std::vector<u8_t> states(count, 0);
        std::vector<std::size_t> chain;
        const auto inactive = [&](std::size_t first)
        {
            std::size_t i = first;
            chain.clear();
            while (states[i] == 0)
            {
                chain.push_back(i);
                const i32 parent = prepared.entities[i].parent;
                if (parent < 0) { break; }
                i = static_cast<std::size_t>(parent);
            }
            bool above = false;
            if (states[i] != 0) { above = states[i] == 2; }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it)
            {
                const entity_t& e = prepared.entities[*it];
                const bool top = e.parent < 0;
                const bool own = e.off || (*it == 0 && desc.first_off);
                const bool off = own || (top ? e.transform && parent_inactive : above);
                states[*it] = off ? 2 : 1;
                above = off;
            }
            return states[first] == 2;
        };

        if (desc.first_off && count > 0 && !prepared.entities[0].off) { reg.emplace<disabled_t>(created[0]); }
        for (std::size_t i = 0; i < count; i++)
        {
            if (inactive(i)) { reg.emplace<disabled_in_hierarchy_t>(created[i]); }
        }

        using enabled_system::state_e;
        const remap_t remap{prepared, created};
        for (const block_t& block : prepared.blocks)
        {
            for (std::size_t k = 0; k < block.entities.size(); k++)
            {
                const u32_t index = block.entities[k];
                const ecs::entity_t entity = created[index];
                const state_e state = block.off[k]         ? state_e::OFF
                                      : states[index] == 2 ? state_e::INACTIVE
                                                           : state_e::ON;

                if (block.entity_fields.empty())
                {
                    block.ops->emplace(reg, entity, state, const_cast<void*>(reflection::value_data(block.values[k])),
                                       false);
                }
                else
                {
                    reflection::any_t copy = block.values[k];
                    remap.fields(block.entity_fields, copy);
                    block.ops->emplace(reg, entity, state, reflection::mutable_value_data(copy), true);
                }
                if (block.on_changed) { block.on_changed.invoke({}, reflection::forward_as_meta(reg), entity); }
            }
        }

        for (std::size_t i = 0; i < count; i++)
        {
            const entity_t& e = prepared.entities[i];
            if (e.parent >= 0)
            {
                transform_system::set_parent(reg, created[i], created[static_cast<std::size_t>(e.parent)]);
            }
            else if (e.transform && link_to_parent) { transform_system::set_parent(reg, created[i], desc.parent); }

            if (!e.unresolved.empty())
            {
                reg.emplace<unresolved_components_t>(created[i], e.unresolved, e.unknown_fields);
            }
            if (e.prefab_part)
            {
                const u64_t instance =
                    e.prefab_root >= 0 ? guids[static_cast<std::size_t>(e.prefab_root)] : e.prefab_instance;
                reg.emplace<prefab_part_t>(created[i], prefab_part_t{instance, e.prefab_source});
            }
        }
        for (const instance_t& instance : prepared.instances)
        {
            reg.emplace<prefab_instance_t>(created[instance.entity], instance.value);
        }
    }
} // namespace tau::instantiate
