#include "snapshot.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/components/prefab.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/log.h"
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
// (type hash, byte size, count, records of entity index + its saved leaves by the type's steps)
// steps: runs of numbers / enums as bytes, entities as snapshot indices, assets as indices into `assets`, the rest
// (strings, lists, accessors) as a kind byte and the value; a struct inside them is a count, then an id and a value
// per field
namespace tau::snapshot
{
    namespace
    {
        constexpr u32 NONE = UINT32_MAX;

        constexpr u8 HAS_PART = 1 << 0;
        constexpr u8 HAS_INSTANCE = 1 << 1;
        constexpr u8 HAS_UNRESOLVED = 1 << 2;

        struct writer_t
        {
            std::vector<u8>& out;

            template <typename T>
            void put(const T& value)
            {
                const size_t at = out.size();
                out.resize(at + sizeof(T));
                std::memcpy(out.data() + at, &value, sizeof(T));
            }

            void put_bytes(const void* data, size_t size)
            {
                const size_t at = out.size();
                out.resize(at + size);
                if (size > 0) { std::memcpy(out.data() + at, data, size); }
            }

            void put_str(const std::string& s)
            {
                put(static_cast<u32>(s.size()));
                put_bytes(s.data(), s.size());
            }

            template <typename T>
            void patch(size_t at, const T& value)
            { std::memcpy(out.data() + at, &value, sizeof(T)); }
        };

        struct reader_t
        {
            const u8* at = nullptr;
            const u8* end = nullptr;
            bool ok = true;

            template <typename T>
            T get()
            {
                T value{};
                if (!ok || static_cast<size_t>(end - at) < sizeof(T))
                {
                    ok = false;
                    return value;
                }
                std::memcpy(&value, at, sizeof(T));
                at += sizeof(T);
                return value;
            }

            const u8* get_bytes(size_t size)
            {
                if (!ok || static_cast<size_t>(end - at) < size)
                {
                    ok = false;
                    return nullptr;
                }
                const u8* bytes = at;
                at += size;
                return bytes;
            }

            std::string get_str()
            {
                const u32 size = get<u32>();
                const u8* bytes = get_bytes(size);
                return bytes ? std::string(reinterpret_cast<const char*>(bytes), size) : std::string{};
            }
        };

        struct capture_t
        {
            const ecs::registry_t& reg;
            writer_t w;
            // entity index -> snapshot index
            std::vector<u32> slot_by_index;
            const std::vector<ecs::entity_t>& entities;
            std::unordered_map<asset_guid_t, u32> asset_slots;
            std::vector<asset_handle_t>& assets;
        };

        u32 entity_slot(const capture_t& c, ecs::entity_t entity)
        {
            const u32 index = static_cast<u32>(entt::to_entity(entity));
            if (entity == ecs::NULL_ENTITY || index >= c.slot_by_index.size()) { return NONE; }
            const u32 slot = c.slot_by_index[index];
            return slot != NONE && c.entities[slot] == entity ? slot : NONE;
        }

        u32 asset_slot(capture_t& c, asset_handle_t handle)
        {
            if (!handle.is_valid()) { return NONE; }
            const auto [it, added] = c.asset_slots.try_emplace(handle.guid, static_cast<u32>(c.assets.size()));
            if (added) { c.assets.push_back(assets::pin(handle)); }
            return it->second;
        }

        using reflection::kind_e;

        // values out as bytes: a kind byte, then the value; a struct's fields are a count, then an id and a value each
        struct stream_writer_t
        {
            capture_t& c;
            // each open struct's count: where it sits, how many so far
            std::vector<std::pair<size_t, u32>> counts;
            std::vector<size_t> field_starts;

            void kind(kind_e kind) { c.w.put(static_cast<u8>(kind)); }

            bool pod(kind_e pod_kind, const void* bytes)
            {
                kind(pod_kind);
                c.w.put_bytes(bytes, pod_size(reflection::layout_of(pod_kind)));
                return true;
            }

            bool string(const std::string& value)
            {
                kind(kind_e::STRING);
                c.w.put_str(value);
                return true;
            }

            bool entity(ecs::entity_t entity)
            {
                kind(kind_e::ENTITY);
                c.w.put(entity_slot(c, entity));
                return true;
            }

            bool enumeration(const reflection::type_t&, i64 value)
            {
                kind(kind_e::ENUM);
                c.w.put(value);
                return true;
            }

            bool asset(const reflection::type_t&, asset_handle_t handle)
            {
                kind(kind_e::ASSET);
                c.w.put(asset_slot(c, handle));
                return true;
            }

            bool asset_list(const reflection::type_t&, std::span<const asset_handle_t> handles)
            {
                kind(kind_e::ASSET_LIST);
                c.w.put(static_cast<u32>(handles.size()));
                for (const asset_handle_t handle : handles) { c.w.put(asset_slot(c, handle)); }
                return true;
            }

            bool begin_list(const reflection::type_t&, u32 count)
            {
                kind(kind_e::LIST);
                c.w.put(count);
                return true;
            }

            void begin_struct(const reflection::type_t&) { kind(kind_e::STRUCT); }

            void begin_fields(const reflection::type_t&)
            {
                counts.emplace_back(c.w.out.size(), 0);
                c.w.put(u32{0});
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
                const size_t start = field_starts.back();
                field_starts.pop_back();
                if (ok)
                {
                    counts.back().second++;
                    return;
                }
                TAU_LOG_WARN("SNAPSHOT", "Field '{}' has unsupported type '{}' -- not kept", field.key(),
                             field.type->key.empty() ? std::string_view{"?"} : field.type->key);
                c.w.out.resize(start);
            }
        };

        enum class step_e : u8
        {
            BYTES,
            ENTITY,
            ASSET,
            VALUE,
        };

        struct step_t
        {
            step_e kind = step_e::BYTES;
            // an accessor's: its owner's
            u32 offset = 0;
            // BYTES
            u32 size = 0;
            // VALUE
            const reflection::leaf_t* leaf = nullptr;
        };

        // a component's saved leaves in order, adjacent numbers and enums merged into one run
        void steps_of(const reflection::type_t& type, std::vector<step_t>& out)
        {
            out.clear();
            for (const reflection::leaf_t& leaf : type.leaves)
            {
                const reflection::type_t& leaf_type = *leaf.field->type;
                if (leaf.not_saved || !reflection::walkable(leaf_type)) { continue; }
                if (leaf.field->accessor())
                {
                    out.push_back({step_e::VALUE, leaf.offset, 0, &leaf});
                    continue;
                }
                if (reflection::is_pod(leaf_type.kind) || leaf_type.kind == kind_e::ENUM)
                {
                    step_t* last = out.empty() ? nullptr : &out.back();
                    if (last && last->kind == step_e::BYTES && last->offset + last->size == leaf.offset)
                    {
                        last->size += leaf_type.size;
                    }
                    else
                    {
                        out.push_back({step_e::BYTES, leaf.offset, leaf_type.size, nullptr});
                    }
                    continue;
                }
                switch (leaf_type.kind)
                {
                case kind_e::ENTITY: out.push_back({step_e::ENTITY, leaf.offset, 0, nullptr}); break;
                case kind_e::ASSET: out.push_back({step_e::ASSET, leaf.offset, 0, nullptr}); break;
                default: out.push_back({step_e::VALUE, leaf.offset, 0, &leaf}); break;
                }
            }
        }

        void put_steps(capture_t& c, stream_writer_t& writer, std::span<const step_t> steps, const u8* instance)
        {
            for (const step_t& step : steps)
            {
                const u8* at = instance + step.offset;
                switch (step.kind)
                {
                case step_e::BYTES: c.w.put_bytes(at, step.size); break;
                case step_e::ENTITY: c.w.put(entity_slot(c, *reinterpret_cast<const ecs::entity_t*>(at))); break;
                case step_e::ASSET: c.w.put(asset_slot(c, *reinterpret_cast<const asset_handle_t*>(at))); break;
                case step_e::VALUE: reflection::visit_leaf(*step.leaf, instance, writer); break;
                }
            }
        }

        void put_entity(capture_t& c, ecs::entity_t entity)
        {
            const ecs::registry_t& reg = c.reg;
            c.w.put(guid_system::of(reg, entity));

            c.w.put(reg.all_of<transform_t>(entity) ? entity_slot(c, transform_system::parent(reg, entity)) : NONE);

            const prefab_part_t* part = reg.try_get<prefab_part_t>(entity);
            const prefab_instance_t* instance = reg.try_get<prefab_instance_t>(entity);
            const unresolved_components_t* unresolved = reg.try_get<unresolved_components_t>(entity);
            c.w.put(static_cast<u8>((part ? HAS_PART : 0) | (instance ? HAS_INSTANCE : 0) |
                                    (unresolved ? HAS_UNRESOLVED : 0)));

            if (part)
            {
                c.w.put(part->instance);
                c.w.put(part->source);
            }
            if (instance)
            {
                c.w.put(asset_slot(c, instance->prefab));
                c.w.put(static_cast<u32>(instance->removed.size()));
                c.w.put_bytes(instance->removed.data(), instance->removed.size() * sizeof(u64));
                c.w.put_str(instance->unresolved);
            }
            if (unresolved)
            {
                c.w.put_str(unresolved->json);
                c.w.put_str(unresolved->fields);
            }
        }

        struct restore_t
        {
            reader_t r;
            const std::vector<ecs::entity_t>& entities;
            const std::vector<asset_handle_t>& assets;
        };

        asset_handle_t asset_at(const restore_t& s, u32 slot)
        { return slot < s.assets.size() ? s.assets[slot] : asset_handle_t{}; }

        ecs::entity_t entity_at(const restore_t& s, u32 slot)
        { return slot < s.entities.size() ? s.entities[slot] : ecs::NULL_ENTITY; }

        // values in from bytes, asked for the field's kind: a value of another kind means the types changed under
        // the snapshot, the section stops
        struct stream_source_t
        {
            restore_t& s;
            u32 count = 0;

            bool take(kind_e kind)
            {
                if (!s.r.ok || s.r.at >= s.r.end || *s.r.at != static_cast<u8>(kind))
                {
                    s.r.ok = false;
                    return false;
                }
                s.r.at++;
                return true;
            }

            bool pod(kind_e kind, void* out)
            {
                const u32 size = pod_size(reflection::layout_of(kind));
                const u8* bytes = take(kind) ? s.r.get_bytes(size) : nullptr;
                if (!bytes) { return false; }
                std::memcpy(out, bytes, size);
                return true;
            }

            bool string(std::string& out)
            {
                if (!take(kind_e::STRING)) { return false; }
                out = s.r.get_str();
                return s.r.ok;
            }

            bool entity(ecs::entity_t& out)
            {
                if (!take(kind_e::ENTITY)) { return false; }
                out = entity_at(s, s.r.get<u32>());
                return s.r.ok;
            }

            bool enumeration(const reflection::type_t&, i64& out)
            {
                if (!take(kind_e::ENUM)) { return false; }
                out = s.r.get<i64>();
                return s.r.ok;
            }

            bool asset(const reflection::type_t&, asset_handle_t& out)
            {
                if (!take(kind_e::ASSET)) { return false; }
                out = asset_at(s, s.r.get<u32>());
                return s.r.ok;
            }

            bool asset_list(const reflection::type_t&, std::vector<asset_handle_t>& out)
            {
                if (!take(kind_e::ASSET_LIST)) { return false; }
                out.resize(s.r.get<u32>());
                for (asset_handle_t& handle : out) { handle = asset_at(s, s.r.get<u32>()); }
                return s.r.ok;
            }

            bool begin_list()
            {
                if (!take(kind_e::LIST)) { return false; }
                count = s.r.get<u32>();
                return s.r.ok;
            }

            template <typename F>
            bool elements(F&& each)
            {
                const u32 n = count;
                for (u32 i = 0; i < n && s.r.ok; i++)
                {
                    if (!each(*this)) { return false; }
                }
                return s.r.ok;
            }

            bool begin_struct() { return take(kind_e::STRUCT); }

            template <typename F>
            bool fields(const reflection::type_t&, F&& each)
            {
                const u32 n = s.r.get<u32>();
                for (u32 i = 0; i < n && s.r.ok; i++)
                {
                    const u32 id = s.r.get<u32>();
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

        bool get_steps(restore_t& s, std::span<const step_t> steps, u8* instance)
        {
            stream_source_t source{s};
            for (const step_t& step : steps)
            {
                u8* at = instance + step.offset;
                switch (step.kind)
                {
                case step_e::BYTES:
                {
                    const u8* bytes = s.r.get_bytes(step.size);
                    if (!bytes) { return false; }
                    std::memcpy(at, bytes, step.size);
                    break;
                }
                case step_e::ENTITY: *reinterpret_cast<ecs::entity_t*>(at) = entity_at(s, s.r.get<u32>()); break;
                case step_e::ASSET: *reinterpret_cast<asset_handle_t*>(at) = asset_at(s, s.r.get<u32>()); break;
                case step_e::VALUE:
                    if (!reflection::read_leaf(*step.leaf, instance, source)) { return false; }
                    break;
                }
            }
            return s.r.ok;
        }

        void get_entity(restore_t& s, ecs::registry_t& reg, ecs::entity_t entity, u32& parent)
        {
            guid_system::assign(reg, entity, s.r.get<u64>());
            parent = s.r.get<u32>();
            const u8 flags = s.r.get<u8>();

            if (flags & HAS_PART)
            {
                prefab_part_t part;
                part.instance = s.r.get<u64>();
                part.source = s.r.get<u64>();
                reg.emplace_or_replace<prefab_part_t>(entity, part);
            }
            if (flags & HAS_INSTANCE)
            {
                prefab_instance_t instance;
                instance.prefab = asset_t<prefab_t>{asset_at(s, s.r.get<u32>())};
                instance.removed.resize(s.r.get<u32>());
                if (const u8* removed = s.r.get_bytes(instance.removed.size() * sizeof(u64)))
                {
                    std::memcpy(instance.removed.data(), removed, instance.removed.size() * sizeof(u64));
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
        snapshot.entity_count = static_cast<u32>(entities.size());
        snapshot.generation = reflection::generation();

        capture_t c{
            .reg = reg,
            .w = {snapshot.bytes},
            .slot_by_index = {},
            .entities = entities,
            .asset_slots = {},
            .assets = snapshot.assets,
        };

        for (u32 slot = 0; slot < entities.size(); slot++)
        {
            guid_system::ensure(reg, entities[slot]);
            const u32 index = static_cast<u32>(entt::to_entity(entities[slot]));
            if (index >= c.slot_by_index.size()) { c.slot_by_index.resize(index + 1, NONE); }
            c.slot_by_index[index] = slot;
        }

        for (const ecs::entity_t entity : entities) { put_entity(c, entity); }

        // a section per pool: a type's components that are off have their own
        stream_writer_t writer{c, {}, {}};
        std::vector<step_t> steps;
        for (auto [pool_id, pool_type] : serialization::detail::component_types_by_pool())
        {
            const auto* pool = reg.storage(pool_id);
            if (!pool || pool->empty()) { continue; }
            const reflection::type_t& type = *pool_type.type;
            steps_of(type, steps);

            c.w.put(type.hash);
            const size_t size_at = c.w.out.size();
            c.w.put(u32{0});
            c.w.put(u8{pool_type.state == enabled_system::state_e::OFF});
            const size_t count_at = c.w.out.size();
            c.w.put(u32{0});

            // snapshot order, not the pool's: restoring adds transforms in it, and new roots append
            u32 count = 0;
            for (u32 slot = 0; slot < entities.size(); slot++)
            {
                const ecs::entity_t entity = entities[slot];
                if (!pool->contains(entity)) { continue; }
                // empty types: no value, their steps none
                const void* instance = pool->value(entity);
                if (!instance && !steps.empty()) { continue; }

                c.w.put(slot);
                put_steps(c, writer, steps, static_cast<const u8*>(instance));
                count++;
            }

            c.w.patch(count_at, count);
            c.w.patch(size_at, static_cast<u32>(c.w.out.size() - size_at - sizeof(u32)));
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
            .r = {snapshot.bytes.data(), snapshot.bytes.data() + snapshot.bytes.size()},
            .entities = entities,
            .assets = snapshot.assets,
        };

        std::vector<u32> parents(entities.size());
        for (size_t i = 0; i < entities.size() && s.r.ok; i++) { get_entity(s, reg, entities[i], parents[i]); }

        bool complete = s.r.ok;
        if (snapshot.generation != reflection::generation())
        {
            TAU_LOG_ERROR("SNAPSHOT", "The types were built again since the capture: components left out");
            s.r.at = s.r.end;
            complete = false;
        }
        std::vector<step_t> steps;
        while (s.r.ok && s.r.at < s.r.end)
        {
            const u32 type_hash = s.r.get<u32>();
            const u32 size = s.r.get<u32>();
            const u8* section_end = s.r.get_bytes(size);
            if (!section_end) { break; }
            section_end += size;
            s.r.at -= size;

            const reflection::type_t* type = reflection::find(type_hash);
            const reflection::component_ops_t* ops = type ? type->component : nullptr;
            if (type) { steps_of(*type, steps); }

            const bool off = s.r.get<u8>() != 0;
            const u32 count = s.r.get<u32>();
            for (u32 i = 0; i < count && ops && s.r.ok; i++)
            {
                const ecs::entity_t entity = entity_at(s, s.r.get<u32>());
                void* instance = ops->get(reg, entity);
                if (!instance)
                {
                    ops->add(reg, entity);
                    instance = ops->get(reg, entity);
                }
                if (!instance || !get_steps(s, steps, static_cast<u8*>(instance)))
                {
                    s.r.ok = false;
                    break;
                }
                if (ops->on_changed) { ops->on_changed(world, entity); }
                // after the fields: the move takes it out from under `instance`
                if (off) { ops->set_enabled(reg, entity, false); }
            }

            if (!ops || !s.r.ok)
            {
                // types changed under the snapshot: rest of the section dropped
                TAU_LOG_ERROR("SNAPSHOT", "Component type {} does not match its snapshot, left out", type_hash);
                complete = false;
            }
            s.r = {section_end, s.r.end, true};
        }
        complete = complete && s.r.ok;

        for (size_t i = 0; i < entities.size(); i++)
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
