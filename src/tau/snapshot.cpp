#include "snapshot.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene_format.h"
#include "tau/components/prefab.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/log.h"
#include "tau/prefab.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
#include "tau/serialization_detail.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// layout: entity records (guid, parent index, prefab tags, unresolved data), then one section per component type
// (type hash, byte size, count, records of entity index + fields); a field is its id, a kind byte and the value
// entity values are snapshot indices, asset values indices into `assets`
namespace tau::snapshot
{
    namespace
    {
        constexpr u32_t NONE = UINT32_MAX;

        constexpr u8_t HAS_PART = 1 << 0;
        constexpr u8_t HAS_INSTANCE = 1 << 1;
        constexpr u8_t HAS_UNRESOLVED = 1 << 2;

        struct writer_t
        {
            std::vector<u8_t>& out;

            template <typename T>
            void put(const T& value)
            {
                const std::size_t at = out.size();
                out.resize(at + sizeof(T));
                std::memcpy(out.data() + at, &value, sizeof(T));
            }

            void put_bytes(const void* data, std::size_t size)
            {
                const std::size_t at = out.size();
                out.resize(at + size);
                if (size > 0) { std::memcpy(out.data() + at, data, size); }
            }

            void put_str(const std::string& s)
            {
                put(static_cast<u32_t>(s.size()));
                put_bytes(s.data(), s.size());
            }

            template <typename T>
            void patch(std::size_t at, const T& value)
            { std::memcpy(out.data() + at, &value, sizeof(T)); }
        };

        struct reader_t
        {
            const u8_t* at = nullptr;
            const u8_t* end = nullptr;
            bool ok = true;

            template <typename T>
            T get()
            {
                T value{};
                if (!ok || static_cast<std::size_t>(end - at) < sizeof(T))
                {
                    ok = false;
                    return value;
                }
                std::memcpy(&value, at, sizeof(T));
                at += sizeof(T);
                return value;
            }

            const u8_t* get_bytes(std::size_t size)
            {
                if (!ok || static_cast<std::size_t>(end - at) < size)
                {
                    ok = false;
                    return nullptr;
                }
                const u8_t* bytes = at;
                at += size;
                return bytes;
            }

            std::string get_str()
            {
                const u32_t size = get<u32_t>();
                const u8_t* bytes = get_bytes(size);
                return bytes ? std::string(reinterpret_cast<const char*>(bytes), size) : std::string{};
            }
        };

        struct capture_t
        {
            reflection::ctx_t& ctx;
            const ecs::registry_t& reg;
            writer_t w;
            // entity index -> snapshot index
            std::vector<u32_t> slot_by_index;
            const std::vector<ecs::entity_t>& entities;
            std::unordered_map<asset_guid_t, u32_t> asset_slots;
            std::vector<asset_handle_t>& assets;
            reflection::type_t string_type;
            reflection::type_t entity_type;
        };

        u32_t entity_slot(const capture_t& c, ecs::entity_t entity)
        {
            const u32_t index = static_cast<u32_t>(entt::to_entity(entity));
            if (entity == ecs::NULL_ENTITY || index >= c.slot_by_index.size()) { return NONE; }
            const u32_t slot = c.slot_by_index[index];
            return slot != NONE && c.entities[slot] == entity ? slot : NONE;
        }

        u32_t asset_slot(capture_t& c, asset_handle_t handle)
        {
            if (!handle.is_valid()) { return NONE; }
            const auto [it, added] = c.asset_slots.try_emplace(handle.guid, static_cast<u32_t>(c.assets.size()));
            if (added) { c.assets.push_back(assets::pin(handle)); }
            return it->second;
        }

        bool put_fields(capture_t& c, reflection::type_t type, reflection::any_t& instance);

        // false: unsupported, nothing usable written
        bool put_value(capture_t& c, reflection::type_t type, reflection::any_t& value)
        {
            if (const std::optional<scene_value_type_e> tag = reflection::pod_tag(type))
            {
                const void* bytes = reflection::value_data(value);
                if (!bytes) { return false; }
                c.w.put(static_cast<u8_t>(*tag));
                c.w.put_bytes(bytes, pod_size(pod_layout(*tag)));
                return true;
            }
            if (type == c.string_type)
            {
                c.w.put(static_cast<u8_t>(scene_value_type_e::STRING));
                c.w.put_str(value.cast<const std::string&>());
                return true;
            }
            if (type == c.entity_type)
            {
                c.w.put(static_cast<u8_t>(scene_value_type_e::ENTITY));
                c.w.put(entity_slot(c, value.cast<ecs::entity_t>()));
                return true;
            }
            if (type.is_enum())
            {
                const reflection::any_t as_int = std::as_const(value).allow_cast<i32>();
                if (!as_int) { return false; }
                c.w.put(static_cast<u8_t>(scene_value_type_e::ENUM));
                c.w.put(as_int.cast<i32>());
                return true;
            }
            if (type.is_sequence_container())
            {
                auto list = value.as_sequence_container();
                const reflection::type_t element_type = list.value_type();

                c.w.put(static_cast<u8_t>(scene_value_type_e::LIST));
                c.w.put(static_cast<u32_t>(list.size()));
                for (reflection::any_t element : list)
                {
                    if (!put_value(c, element_type, element)) { return false; }
                }
                return true;
            }
            if (type.data().begin() != type.data().end())
            {
                c.w.put(static_cast<u8_t>(scene_value_type_e::STRUCT));
                return put_fields(c, type, value);
            }
            return false;
        }

        // the rules of saving: NOT_SAVED skipped, asset fields by their editor prop
        bool put_fields(capture_t& c, reflection::type_t type, reflection::any_t& instance)
        {
            const std::size_t count_at = c.w.out.size();
            c.w.put(u32_t{0});

            u32_t count = 0;
            for (auto [data_id, data] : type.data())
            {
                const reflection::editor_prop_t* prop = static_cast<reflection::editor_prop_t*>(data.custom());
                if (prop && has_flag(prop->flags, reflection::prop_flags_e::NOT_SAVED)) { continue; }

                const std::size_t field_at = c.w.out.size();
                c.w.put(static_cast<u32_t>(data_id));

                reflection::any_t value = data.get(instance);
                if (prop && prop->asset_type_hash != 0 && prop->is_list)
                {
                    const std::vector<asset_handle_t> handles = reflection::assets_of(value);
                    c.w.put(static_cast<u8_t>(scene_value_type_e::ASSET_REF_LIST));
                    c.w.put(static_cast<u32_t>(handles.size()));
                    for (const asset_handle_t handle : handles) { c.w.put(asset_slot(c, handle)); }
                }
                else if (prop && prop->asset_type_hash != 0)
                {
                    c.w.put(static_cast<u8_t>(scene_value_type_e::ASSET_REF));
                    c.w.put(asset_slot(c, reflection::asset_of(value)));
                }
                else if (!put_value(c, data.type(), value))
                {
                    TAU_LOG_WARN("SNAPSHOT", "Field '{}' has unsupported type '{}' -- not kept",
                                 reflection::meta_key(data.name(), data_id),
                                 data.type().name().empty() ? std::string_view{"?"} : data.type().name());
                    c.w.out.resize(field_at);
                    continue;
                }
                count++;
            }

            c.w.patch(count_at, count);
            return true;
        }

        void put_entity(capture_t& c, ecs::entity_t entity)
        {
            const ecs::registry_t& reg = c.reg;
            c.w.put(guid_system::of(reg, entity));

            c.w.put(reg.all_of<transform_t>(entity) ? entity_slot(c, transform_system::parent(reg, entity)) : NONE);

            const prefab_part_t* part = reg.try_get<prefab_part_t>(entity);
            const prefab_instance_t* instance = reg.try_get<prefab_instance_t>(entity);
            const unresolved_components_t* unresolved = reg.try_get<unresolved_components_t>(entity);
            c.w.put(static_cast<u8_t>((part ? HAS_PART : 0) | (instance ? HAS_INSTANCE : 0) |
                                      (unresolved ? HAS_UNRESOLVED : 0)));

            if (part)
            {
                c.w.put(part->instance);
                c.w.put(part->source);
            }
            if (instance)
            {
                c.w.put(asset_slot(c, instance->prefab));
                c.w.put(static_cast<u32_t>(instance->removed.size()));
                c.w.put_bytes(instance->removed.data(), instance->removed.size() * sizeof(u64_t));
                c.w.put_str(instance->unresolved);

                // flattening reads the nested ones, a collect during Play must not free them
                if (const prefab_t* prefab = assets::get(instance->prefab))
                {
                    std::vector<asset_handle_t> nested;
                    prefab::collect_nested(prefab->data, nested);
                    for (const asset_handle_t handle : nested) { asset_slot(c, handle); }
                }
            }
            if (unresolved)
            {
                c.w.put_str(unresolved->json);
                c.w.put_str(unresolved->fields);
            }
        }

        struct restore_t
        {
            reflection::ctx_t& ctx;
            reader_t r;
            const std::vector<ecs::entity_t>& entities;
            const std::vector<asset_handle_t>& assets;
        };

        asset_handle_t asset_at(const restore_t& s, u32_t slot)
        { return slot < s.assets.size() ? s.assets[slot] : asset_handle_t{}; }

        ecs::entity_t entity_at(const restore_t& s, u32_t slot)
        { return slot < s.entities.size() ? s.entities[slot] : ecs::NULL_ENTITY; }

        bool get_fields(restore_t& s, reflection::any_t& object, reflection::type_t type);

        // built on `current` like a load, empty when the value does not fit
        reflection::any_t get_value(restore_t& s, reflection::type_t type, reflection::any_t current)
        {
            const scene_value_type_e kind = static_cast<scene_value_type_e>(s.r.get<u8_t>());
            if (const pod_layout_t layout = pod_layout(kind); layout.count > 0)
            {
                const u8_t* bytes = s.r.get_bytes(pod_size(layout));
                if (!bytes) { return {}; }
                if (!current) { current = type.construct(); }
                void* target = current ? reflection::mutable_value_data(current) : nullptr;
                if (!target) { return {}; }
                std::memcpy(target, bytes, pod_size(layout));
                return current;
            }

            switch (kind)
            {
            case scene_value_type_e::ENUM: return reflection::any_t{s.ctx, s.r.get<i32>()};
            case scene_value_type_e::STRING: return reflection::any_t{s.ctx, s.r.get_str()};
            case scene_value_type_e::ENTITY: return reflection::any_t{s.ctx, entity_at(s, s.r.get<u32_t>())};
            case scene_value_type_e::STRUCT:
                if (!current) { current = type.construct(); }
                if (!current || !get_fields(s, current, type)) { return {}; }
                return current;
            case scene_value_type_e::LIST:
            {
                const u32_t count = s.r.get<u32_t>();
                if (!current) { current = type.construct(); }
                if (!current || !type.is_sequence_container()) { return {}; }

                auto list = current.as_sequence_container();
                const reflection::type_t element_type = list.value_type();
                list.clear();
                for (u32_t i = 0; i < count && s.r.ok; i++)
                {
                    reflection::any_t element = get_value(s, element_type, {});
                    if (!element || !element.allow_cast(element_type)) { return {}; }
                    list.insert(list.end(), element);
                }
                return current;
            }
            default: break;
            }

            s.r.ok = false;
            return {};
        }

        bool get_fields(restore_t& s, reflection::any_t& object, reflection::type_t type)
        {
            const u32_t count = s.r.get<u32_t>();
            for (u32_t i = 0; i < count && s.r.ok; i++)
            {
                const u32_t id = s.r.get<u32_t>();
                const reflection::data_t data = type.data(id);
                if (!data) { return false; }

                if (!s.r.ok || s.r.at >= s.r.end) { return false; }

                reflection::any_t value;
                const scene_value_type_e kind = static_cast<scene_value_type_e>(*s.r.at);
                if (kind == scene_value_type_e::ASSET_REF)
                {
                    s.r.get<u8_t>();
                    value = reflection::any_t{s.ctx, asset_at(s, s.r.get<u32_t>())};
                }
                else if (kind == scene_value_type_e::ASSET_REF_LIST)
                {
                    s.r.get<u8_t>();
                    std::vector<asset_handle_t> handles(s.r.get<u32_t>());
                    for (asset_handle_t& handle : handles) { handle = asset_at(s, s.r.get<u32_t>()); }
                    value = reflection::any_t{s.ctx, std::move(handles)};
                }
                else
                {
                    value = get_value(s, data.type(), data.get(object));
                }

                if (!s.r.ok || !value || !data.set(object, value)) { return false; }
            }
            return s.r.ok;
        }

        void get_entity(restore_t& s, ecs::registry_t& reg, ecs::entity_t entity, u32_t& parent)
        {
            guid_system::assign(reg, entity, s.r.get<u64_t>());
            parent = s.r.get<u32_t>();
            const u8_t flags = s.r.get<u8_t>();

            if (flags & HAS_PART)
            {
                prefab_part_t part;
                part.instance = s.r.get<u64_t>();
                part.source = s.r.get<u64_t>();
                reg.emplace_or_replace<prefab_part_t>(entity, part);
            }
            if (flags & HAS_INSTANCE)
            {
                prefab_instance_t instance;
                instance.prefab = asset_t<prefab_t>{asset_at(s, s.r.get<u32_t>())};
                instance.removed.resize(s.r.get<u32_t>());
                if (const u8_t* removed = s.r.get_bytes(instance.removed.size() * sizeof(u64_t)))
                {
                    std::memcpy(instance.removed.data(), removed, instance.removed.size() * sizeof(u64_t));
                }
                instance.unresolved = s.r.get_str();
                reg.emplace_or_replace<prefab_instance_t>(entity, std::move(instance));
            }
            if (flags & HAS_UNRESOLVED)
            {
                unresolved_components_t unresolved;
                unresolved.json = s.r.get_str();
                unresolved.fields = s.r.get_str();
                reg.emplace_or_replace<unresolved_components_t>(entity, std::move(unresolved));
            }
        }
    } // namespace

    snapshot_t capture(world_t& world)
    {
        ZoneScoped;

        ecs::registry_t& reg = world.registry;
        const std::vector<ecs::entity_t> entities = serialization::detail::hierarchy_order(reg);

        snapshot_t snapshot;
        snapshot.entity_count = static_cast<u32_t>(entities.size());

        capture_t c{
            .ctx = *world.reflection_ctx,
            .reg = reg,
            .w = {snapshot.bytes},
            .slot_by_index = {},
            .entities = entities,
            .asset_slots = {},
            .assets = snapshot.assets,
            .string_type = reflection::resolve<std::string>(*world.reflection_ctx),
            .entity_type = reflection::resolve<ecs::entity_t>(*world.reflection_ctx),
        };

        for (u32_t slot = 0; slot < entities.size(); slot++)
        {
            guid_system::ensure(reg, entities[slot]);
            const u32_t index = static_cast<u32_t>(entt::to_entity(entities[slot]));
            if (index >= c.slot_by_index.size()) { c.slot_by_index.resize(index + 1, NONE); }
            c.slot_by_index[index] = slot;
        }

        for (const ecs::entity_t entity : entities) { put_entity(c, entity); }

        // a section per pool: a type's components that are off have their own
        for (auto [pool_id, pool_type] : serialization::detail::component_types_by_pool(world))
        {
            const auto* pool = reg.storage(pool_id);
            if (!pool || pool->empty()) { continue; }
            const reflection::type_t& type = pool_type.type;

            c.w.put(static_cast<u32_t>(type.alias()));
            const std::size_t size_at = c.w.out.size();
            c.w.put(u32_t{0});
            c.w.put(u8_t{pool_type.state == enabled_system::state_e::OFF});
            const std::size_t count_at = c.w.out.size();
            c.w.put(u32_t{0});

            // snapshot order, not the pool's: restoring adds transforms in it, and new roots append
            u32_t count = 0;
            const reflection::func_t get_func = type.func("get"_h);
            for (u32_t slot = 0; slot < entities.size(); slot++)
            {
                const ecs::entity_t entity = entities[slot];
                if (!pool->contains(entity)) { continue; }
                reflection::any_t instance = get_func.invoke({}, reflection::forward_as_meta(reg), entity);
                if (!instance) { continue; }

                c.w.put(slot);
                put_fields(c, type, instance);
                count++;
            }

            c.w.patch(count_at, count);
            c.w.patch(size_at, static_cast<u32_t>(c.w.out.size() - size_at - sizeof(u32_t)));
        }

        return snapshot;
    }

    bool restore(world_t& world, const snapshot_t& snapshot)
    {
        ZoneScoped;

        ecs::registry_t& reg = world.registry;

        std::vector<ecs::entity_t> entities(snapshot.entity_count);
        for (ecs::entity_t& entity : entities) { entity = reg.create(); }

        restore_t s{
            .ctx = *world.reflection_ctx,
            .r = {snapshot.bytes.data(), snapshot.bytes.data() + snapshot.bytes.size()},
            .entities = entities,
            .assets = snapshot.assets,
        };

        std::vector<u32_t> parents(entities.size());
        for (std::size_t i = 0; i < entities.size() && s.r.ok; i++) { get_entity(s, reg, entities[i], parents[i]); }

        bool complete = s.r.ok;
        while (s.r.ok && s.r.at < s.r.end)
        {
            const u32_t type_hash = s.r.get<u32_t>();
            const u32_t size = s.r.get<u32_t>();
            const u8_t* section_end = s.r.get_bytes(size);
            if (!section_end) { break; }
            section_end += size;
            s.r.at -= size;

            const reflection::type_t type = reflection::resolve(s.ctx, type_hash);
            const reflection::func_t get_func = type ? type.func("get"_h) : reflection::func_t{};
            const reflection::func_t add_func = type ? type.func("add"_h) : reflection::func_t{};
            const reflection::func_t on_changed = type ? type.func("on_changed"_h) : reflection::func_t{};
            const enabled_system::component_ops_t ops =
                type ? reflection::component_ops(type) : enabled_system::component_ops_t{};

            const bool off = s.r.get<u8_t>() != 0;
            const u32_t count = s.r.get<u32_t>();
            for (u32_t i = 0; i < count && get_func && s.r.ok; i++)
            {
                const ecs::entity_t entity = entity_at(s, s.r.get<u32_t>());
                reflection::any_t instance = get_func.invoke({}, reflection::forward_as_meta(reg), entity);
                if (!instance && add_func)
                {
                    add_func.invoke({}, reflection::forward_as_meta(reg), entity);
                    instance = get_func.invoke({}, reflection::forward_as_meta(reg), entity);
                }
                if (!instance || !get_fields(s, instance, type))
                {
                    s.r.ok = false;
                    break;
                }
                if (on_changed) { on_changed.invoke({}, reflection::forward_as_meta(reg), entity); }
                // after the fields: the move takes it out from under `instance`
                if (off && ops.set_enabled) { ops.set_enabled(reg, entity, false); }
            }

            if (!get_func || !s.r.ok)
            {
                // types changed under the snapshot: rest of the section dropped
                TAU_LOG_ERROR("SNAPSHOT", "Component type {} does not match its snapshot, left out", type_hash);
                complete = false;
            }
            s.r = {section_end, s.r.end, true};
        }
        complete = complete && s.r.ok;

        for (std::size_t i = 0; i < entities.size(); i++)
        {
            const ecs::entity_t parent = entity_at(s, parents[i]);
            if (parent == ecs::NULL_ENTITY || !reg.all_of<transform_t>(entities[i]) || !reg.all_of<transform_t>(parent))
            {
                continue;
            }
            transform_system::set_parent(reg, entities[i], parent);
        }
        // entities below turned off ones: their components go off now
        enabled_system::refresh(world);

        if (!complete) { TAU_LOG_ERROR("SNAPSHOT", "Snapshot restored incompletely"); }
        return complete;
    }

    void release(snapshot_t& snapshot)
    {
        for (const asset_handle_t handle : snapshot.assets) { assets::unpin(handle); }
        snapshot = {};
    }
} // namespace tau::snapshot
