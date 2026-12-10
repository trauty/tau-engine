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
#include "tau/reflection_visit.h"
#include "tau/serialization_detail.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <cstring>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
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
            const ecs::registry_t& reg;
            writer_t w;
            // entity index -> snapshot index
            std::vector<u32_t> slot_by_index;
            const std::vector<ecs::entity_t>& entities;
            std::unordered_map<asset_guid_t, u32_t> asset_slots;
            std::vector<asset_handle_t>& assets;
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

        // values out as bytes: a kind byte, then the value; a struct's fields are a count, then an id and a value each
        struct stream_writer_t
        {
            capture_t& c;
            // each open struct's count: where it sits, how many so far
            std::vector<std::pair<std::size_t, u32_t>> counts;
            std::vector<std::size_t> field_starts;

            void kind(scene_value_type_e kind) { c.w.put(static_cast<u8_t>(kind)); }

            bool pod(scene_value_type_e tag, const void* bytes)
            {
                kind(tag);
                c.w.put_bytes(bytes, pod_size(pod_layout(tag)));
                return true;
            }

            bool string(const std::string& value)
            {
                kind(scene_value_type_e::STRING);
                c.w.put_str(value);
                return true;
            }

            bool entity(ecs::entity_t entity)
            {
                kind(scene_value_type_e::ENTITY);
                c.w.put(entity_slot(c, entity));
                return true;
            }

            bool enumeration(const reflection::type_t&, i32 value)
            {
                kind(scene_value_type_e::ENUM);
                c.w.put(value);
                return true;
            }

            bool asset(const reflection::editor_prop_t&, asset_handle_t handle)
            {
                kind(scene_value_type_e::ASSET_REF);
                c.w.put(asset_slot(c, handle));
                return true;
            }

            bool asset_list(const reflection::editor_prop_t&, std::span<const asset_handle_t> handles)
            {
                kind(scene_value_type_e::ASSET_REF_LIST);
                c.w.put(static_cast<u32_t>(handles.size()));
                for (const asset_handle_t handle : handles) { c.w.put(asset_slot(c, handle)); }
                return true;
            }

            bool begin_list(const reflection::type_t&, std::size_t count)
            {
                kind(scene_value_type_e::LIST);
                c.w.put(static_cast<u32_t>(count));
                return true;
            }

            void begin_struct(const reflection::type_t&) { kind(scene_value_type_e::STRUCT); }

            void begin_fields(const reflection::type_t&)
            {
                counts.emplace_back(c.w.out.size(), 0);
                c.w.put(u32_t{0});
            }

            void end_fields()
            {
                c.w.patch(counts.back().first, counts.back().second);
                counts.pop_back();
            }

            bool begin_field(const reflection::field_t& field)
            {
                field_starts.push_back(c.w.out.size());
                c.w.put(field.id);
                return true;
            }

            void end_field(const reflection::field_t& field, bool ok)
            {
                const std::size_t start = field_starts.back();
                field_starts.pop_back();
                if (ok)
                {
                    counts.back().second++;
                    return;
                }
                TAU_LOG_WARN("SNAPSHOT", "Field '{}' has unsupported type '{}' -- not kept", field.key(),
                             field.data.type().name().empty() ? std::string_view{"?"} : field.data.type().name());
                c.w.out.resize(start);
            }
        };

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

        // values in from bytes, asked for the field's kind: a value of another kind means the types changed under
        // the snapshot, the section stops
        struct stream_source_t
        {
            restore_t& s;
            u32_t count = 0;

            bool take(scene_value_type_e kind)
            {
                if (!s.r.ok || s.r.at >= s.r.end || *s.r.at != static_cast<u8_t>(kind))
                {
                    s.r.ok = false;
                    return false;
                }
                s.r.at++;
                return true;
            }

            bool pod(scene_value_type_e tag, void* out)
            {
                const u8_t* bytes = take(tag) ? s.r.get_bytes(pod_size(pod_layout(tag))) : nullptr;
                if (!bytes) { return false; }
                std::memcpy(out, bytes, pod_size(pod_layout(tag)));
                return true;
            }

            bool string(std::string& out)
            {
                if (!take(scene_value_type_e::STRING)) { return false; }
                out = s.r.get_str();
                return s.r.ok;
            }

            bool entity(ecs::entity_t& out)
            {
                if (!take(scene_value_type_e::ENTITY)) { return false; }
                out = entity_at(s, s.r.get<u32_t>());
                return s.r.ok;
            }

            reflection::any_t enumeration(const reflection::type_t&)
            {
                if (!take(scene_value_type_e::ENUM)) { return {}; }
                const i32 value = s.r.get<i32>();
                return s.r.ok ? reflection::any_t{s.ctx, value} : reflection::any_t{};
            }

            bool asset(const reflection::editor_prop_t&, asset_handle_t& out)
            {
                if (!take(scene_value_type_e::ASSET_REF)) { return false; }
                out = asset_at(s, s.r.get<u32_t>());
                return s.r.ok;
            }

            bool asset_list(const reflection::editor_prop_t&, std::vector<asset_handle_t>& out)
            {
                if (!take(scene_value_type_e::ASSET_REF_LIST)) { return false; }
                out.resize(s.r.get<u32_t>());
                for (asset_handle_t& handle : out) { handle = asset_at(s, s.r.get<u32_t>()); }
                return s.r.ok;
            }

            bool begin_list()
            {
                if (!take(scene_value_type_e::LIST)) { return false; }
                count = s.r.get<u32_t>();
                return s.r.ok;
            }

            template <typename F>
            bool elements(F&& each)
            {
                const u32_t n = count;
                for (u32_t i = 0; i < n && s.r.ok; i++)
                {
                    if (!each(*this)) { return false; }
                }
                return s.r.ok;
            }

            bool begin_struct() { return take(scene_value_type_e::STRUCT); }

            template <typename F>
            bool fields(const reflection::type_t&, F&& each)
            {
                const u32_t n = s.r.get<u32_t>();
                for (u32_t i = 0; i < n && s.r.ok; i++)
                {
                    const u32_t id = s.r.get<u32_t>();
                    if (!s.r.ok || !each(id, *this)) { return false; }
                }
                return s.r.ok;
            }

            bool fail()
            {
                s.r.ok = false;
                return false;
            }
            bool element_misfit(stream_source_t&) { return fail(); }
            bool missing_field(stream_source_t&) { return fail(); }
            bool not_taken(const reflection::field_t&, stream_source_t&) { return fail(); }
        };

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
            .reg = reg,
            .w = {snapshot.bytes},
            .slot_by_index = {},
            .entities = entities,
            .asset_slots = {},
            .assets = snapshot.assets,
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
        stream_writer_t writer{c, {}, {}};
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
            const std::vector<reflection::field_t> fields = reflection::fields_for<stream_writer_t>(type);
            for (u32_t slot = 0; slot < entities.size(); slot++)
            {
                const ecs::entity_t entity = entities[slot];
                if (!pool->contains(entity)) { continue; }
                reflection::any_t instance = get_func.invoke({}, reflection::forward_as_meta(reg), entity);
                if (!instance) { continue; }

                c.w.put(slot);
                reflection::visit_fields(type, fields, instance, writer);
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

            const std::vector<reflection::field_t> fields =
                type ? reflection::fields_of(type, false) : std::vector<reflection::field_t>{};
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
                stream_source_t source{s};
                if (!instance || !reflection::read_fields(s.ctx, type, fields, instance, source) || !s.r.ok)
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
