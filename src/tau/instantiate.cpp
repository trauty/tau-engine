#include "instantiate.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/components/enabled.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/guid.h"
#include "tau/log.h"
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
        using reflection::kind_e;
        using reflection::type_t;

        // the saved fields whose value holds an entity somewhere
        std::vector<const field_t*> entity_fields_of(const type_t& type)
        {
            std::vector<const field_t*> out;
            for (const field_t& field : type.fields)
            {
                if (!field.not_saved && field.type->holds_entities) { out.push_back(&field); }
            }
            return out;
        }

        // the struct types below the fields that hold entities, each once
        void add_struct_fields(prepared_t& out, const std::vector<const field_t*>& fields)
        {
            for (const field_t* field : fields)
            {
                const type_t* type = field->type;
                if (type->kind == kind_e::LIST) { type = type->element; }
                if (type->kind != kind_e::STRUCT) { continue; }

                const auto known = [type](const auto& entry) { return entry.first == type; };
                if (std::any_of(out.struct_entity_fields.begin(), out.struct_entity_fields.end(), known)) { continue; }
                out.struct_entity_fields.emplace_back(type, entity_fields_of(*type));
                add_struct_fields(out, std::vector<const field_t*>(out.struct_entity_fields.back().second));
            }
        }

        struct remap_t
        {
            const prepared_t& prepared;
            std::span<const ecs::entity_t> created;

            void value(const type_t& type, void* data) const
            {
                switch (type.kind)
                {
                case kind_e::ENTITY:
                {
                    ecs::entity_t& entity = *static_cast<ecs::entity_t*>(data);
                    const u32 index = static_cast<u32>(entity);
                    entity = index < created.size() ? created[index] : ecs::NULL_ENTITY;
                    return;
                }
                case kind_e::LIST:
                {
                    const type_t& element = *type.element;
                    const u32 count = type.list.size(data);
                    u8* at = count ? static_cast<u8*>(type.list.data(data)) : nullptr;
                    for (u32 i = 0; i < count; i++)
                    {
                        this->value(element, at + static_cast<size_t>(i) * element.size);
                    }
                    return;
                }
                case kind_e::STRUCT:
                    for (const auto& [struct_type, fields] : prepared.struct_entity_fields)
                    {
                        if (struct_type == &type) { this->fields(fields, data); }
                    }
                    return;
                default: return;
                }
            }

            void fields(std::span<const field_t* const> fields, void* object) const
            {
                for (const field_t* field : fields)
                {
                    if (field->accessor())
                    {
                        reflection::value_t value(field->type);
                        field->get(object, value.data());
                        this->value(*field->type, value.data());
                        field->set(object, value.data());
                    }
                    else
                    {
                        this->value(*field->type, static_cast<u8*>(object) + field->offset);
                    }
                }
            }
        };
    } // namespace

    prepared_t prepare(const scene_t& scene, std::string_view owner, const std::atomic<bool>* cancel)
    {
        using namespace serialization::detail;

        prepared_t out;
        out.generation = reflection::generation();
        out.generated_ids = scene.generated_ids;
        const size_t count = scene.entities.size();

        // an entity field decodes to the index of the entity it names
        std::unordered_map<u64, ecs::entity_t> by_id;
        for (size_t i = 0; i < count; i++)
        {
            by_id.emplace(scene.entities[i].id, static_cast<ecs::entity_t>(static_cast<u32>(i)));
        }
        const entity_refs_t refs{.by_file_id = &by_id};

        const type_t* transform_type = reflection::type_of<transform_t>();
        const type_t* disabled_type = reflection::type_of<disabled_t>();
        std::unordered_map<const type_t*, size_t> block_of;
        std::vector<scene_property_t> rest;
        std::vector<std::string> unknown;

        out.entities.resize(count);
        for (size_t i = 0; i < count; i++)
        {
            if (cancel && cancel->load(std::memory_order_relaxed)) { return {}; }

            const scene_entity_t& scene_entity = scene.entities[i];
            entity_t& entity = out.entities[i];
            entity.id = scene_entity.id;

            nlohmann::json unresolved = nlohmann::json::object();
            nlohmann::json unknown_fields = nlohmann::json::object();
            for (const scene_component_t& comp : scene_entity.components)
            {
                const type_t* type = reflection::find(comp.type_hash);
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

                const reflection::component_ops_t* ops = type->component;
                if (!ops) { continue; }

                auto [slot, added] = block_of.try_emplace(type, out.blocks.size());
                if (added)
                {
                    block_t& block = out.blocks.emplace_back();
                    block.type = type;
                    block.ops = ops;
                    block.entity_fields = entity_fields_of(*type);
                    block.values = reflection::column_t(type);
                    add_struct_fields(out, block.entity_fields);
                }
                block_t& block = out.blocks[slot->second];
                void* value = block.values.push();

                const std::optional<bool> flag = take_enabled(comp.properties, rest);
                unknown.clear();
                apply_fields({type, value}, flag ? rest : comp.properties, refs, key,
                             comp.source_json.empty() ? nullptr : &unknown);
                if (!unknown.empty())
                {
                    const nlohmann::json saved = nlohmann::json::parse(comp.source_json, nullptr, false);
                    nlohmann::json kept = nlohmann::json::object();
                    for (const std::string& field : unknown)
                    {
                        if (saved.is_object() && saved.contains(field)) { kept[field] = saved[field]; }
                    }
                    if (!kept.empty()) { unknown_fields[std::string(type->key)] = kept; }
                }

                block.entities.push_back(static_cast<u32>(i));
                block.off.push_back(flag.has_value() && !*flag);
                entity.transform = entity.transform || type == transform_type;
                entity.off = entity.off || type == disabled_type;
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
                    entity.prefab_root = static_cast<i32>(static_cast<u32>(root->second));
                }
            }
            if (tags.root)
            {
                instance_t& instance = out.instances.emplace_back();
                instance.entity = static_cast<u32>(i);
                instance.value.removed = tags.removed;
                instance.value.unresolved = tags.unresolved;
                const std::string ref = assets::resolve(tags.guid, tags.path);
                if (!ref.empty()) { instance.value.prefab = assets::load<prefab_t>(ref); }
            }
        }

        for (size_t i = 0; i < count; i++)
        {
            const u64 parent_id = scene.entities[i].parent;
            if (parent_id == 0) { continue; }

            const auto parent = by_id.find(parent_id);
            const i32 index = parent != by_id.end() ? static_cast<i32>(static_cast<u32>(parent->second)) : -1;
            if (index < 0 || !out.entities[i].transform || !out.entities[static_cast<size_t>(index)].transform)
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
        for (size_t i = 0; i < count; i++)
        {
            size_t steps = 0;
            for (i32 at = out.entities[i].parent; at >= 0 && steps <= count; at = out.entities[at].parent) { steps++; }
            if (steps > count)
            {
                TAU_LOG_WARN("SCENE", "Entity {} of {} is its own ancestor, left without a parent", i, owner);
                out.entities[i].parent = -1;
            }
        }
        return out;
    }

    void scene_guids(const world_t& world, const prepared_t& prepared, std::vector<u64>& out)
    {
        out.resize(prepared.entities.size());
        for (size_t i = 0; i < prepared.entities.size(); i++)
        {
            const u64 id = prepared.entities[i].id;
            const bool fresh =
                prepared.generated_ids || id == 0 || guid_system::find(world.registry, id) != ecs::NULL_ENTITY;
            out[i] = fresh ? guid::generate() : id;
        }
    }

    void commit(world_t& world, const prepared_t& prepared, const commit_desc_t& desc, std::span<const u64> guids,
                std::vector<ecs::entity_t>& created)
    {
        ecs::registry_t& reg = world.registry;
        const size_t count = prepared.entities.size();
        created.resize(count);
        reg.create(created.begin(), created.end());
        for (size_t i = 0; i < count; i++) { guid_system::assign(reg, created[i], guids[i]); }

        const bool link_to_parent =
            desc.parent != ecs::NULL_ENTITY && reg.valid(desc.parent) && reg.all_of<transform_t>(desc.parent);
        const bool parent_inactive = link_to_parent && enabled_system::inactive(reg, desc.parent);

        // each entity's state from its parent's and its flag, placed now: nothing moves at the stage's end
        // 0 not known yet, 1 active, 2 inactive
        std::vector<u8> states(count, 0);
        std::vector<size_t> chain;
        const auto inactive = [&](size_t first)
        {
            size_t i = first;
            chain.clear();
            while (states[i] == 0)
            {
                chain.push_back(i);
                const i32 parent = prepared.entities[i].parent;
                if (parent < 0) { break; }
                i = static_cast<size_t>(parent);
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
        for (size_t i = 0; i < count; i++)
        {
            if (inactive(i)) { reg.emplace<disabled_in_hierarchy_t>(created[i]); }
        }

        using enabled_system::state_e;
        const remap_t remap{prepared, created};
        for (const block_t& block : prepared.blocks)
        {
            for (size_t k = 0; k < block.entities.size(); k++)
            {
                const u32 index = block.entities[k];
                const ecs::entity_t entity = created[index];
                const state_e state = block.off[k]         ? state_e::OFF
                                      : states[index] == 2 ? state_e::INACTIVE
                                                           : state_e::ON;

                if (block.entity_fields.empty())
                {
                    block.ops->emplace(reg, entity, state, const_cast<void*>(block.values.at(static_cast<u32>(k))),
                                       false);
                }
                else
                {
                    reflection::value_t copy(block.type, block.values.at(static_cast<u32>(k)));
                    remap.fields(block.entity_fields, copy.data());
                    block.ops->emplace(reg, entity, state, copy.data(), true);
                }
                if (block.ops->on_changed) { block.ops->on_changed(world, entity); }
            }
        }

        for (size_t i = 0; i < count; i++)
        {
            const entity_t& e = prepared.entities[i];
            if (e.parent >= 0)
            {
                transform_system::set_parent(reg, created[i], created[static_cast<size_t>(e.parent)]);
            }
            else if (e.transform && link_to_parent) { transform_system::set_parent(reg, created[i], desc.parent); }

            if (!e.unresolved.empty())
            {
                reg.emplace<unresolved_components_t>(created[i], e.unresolved, e.unknown_fields);
            }
            if (e.prefab_part)
            {
                const u64 instance = e.prefab_root >= 0 ? guids[static_cast<size_t>(e.prefab_root)] : e.prefab_instance;
                reg.emplace<prefab_part_t>(created[i], prefab_part_t{instance, e.prefab_source});
            }
        }
        for (const instance_t& instance : prepared.instances)
        {
            reg.emplace<prefab_instance_t>(created[instance.entity], instance.value);
        }
    }
} // namespace tau::instantiate
