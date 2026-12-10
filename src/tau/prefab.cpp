#include "prefab.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/components/prefab.h"
#include "tau/components/transform.h"
#include "tau/guid.h"
#include "tau/instantiate.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/prefab_data.h"
#include "tau/scene_internal.h"
#include "tau/serialization.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tau::prefab
{
    namespace
    {
        // a prefab's decoded data; the world's thread only
        struct cached_t
        {
            const reflection::ctx_t* ctx = nullptr;
            // the prefab, then every prefab its flat data came from, with their generations when decoded
            std::vector<std::pair<asset_t<prefab_t>, u32_t>> sources;
            std::unique_ptr<instantiate::prepared_t> prepared;
        };

        std::unordered_map<asset_guid_t, cached_t> g_cache;
        std::unordered_set<asset_guid_t> g_warned;
        std::vector<u64_t> g_guids;
        std::vector<ecs::entity_t> g_created;

        bool current(const cached_t& cached, const reflection::ctx_t* ctx)
        {
            if (cached.ctx != ctx) { return false; }
            for (const auto& [handle, generation] : cached.sources)
            {
                const prefab_t* prefab = assets::get(handle);
                if (!prefab || prefab->generation != generation) { return false; }
            }
            return true;
        }

        // the values hold a game library's types: gone before its code is
        u32_t drop_all(void*)
        {
            const u32_t count = static_cast<u32_t>(g_cache.size());
            g_cache.clear();
            return count;
        }

        const modules::unload_hook_registrar_t g_unload({"prepared prefab(s)", &drop_all});

        const instantiate::prepared_t* prepared_of(world_t& world, asset_t<prefab_t> prefab)
        {
            const prefab_t* data = assets::get(prefab);
            if (!data) { return nullptr; }

            if (const auto it = g_cache.find(prefab.guid());
                it != g_cache.end() && current(it->second, world.reflection_ctx))
            {
                return it->second.prepared.get();
            }
            std::erase_if(g_cache, [](const auto& entry) { return !assets::get(entry.second.sources.front().first); });

            cached_t cached;
            cached.ctx = world.reflection_ctx;
            cached.sources.emplace_back(prefab, data->generation);
            const prefab_data::lookup_t lookup = prefab_data::flattening(
                [&cached](asset_guid_t guid, const std::string& path) -> const nlohmann::json*
                {
                    const std::string ref = assets::resolve(guid, path);
                    if (ref.empty()) { return nullptr; }
                    const asset_t<prefab_t> handle = assets::load<prefab_t>(ref);
                    const prefab_t* loaded = assets::get(handle);
                    if (!loaded) { return nullptr; }
                    cached.sources.emplace_back(handle, loaded->generation);
                    return &loaded->data;
                });

            const std::string name = assets::path_of(prefab);
            const nlohmann::json* flat = prefab_data::lookup_asset(lookup, prefab);
            if (!flat) { return nullptr; }
            cached.prepared = std::make_unique<instantiate::prepared_t>(
                instantiate::prepare(*world.reflection_ctx, serialization::scene_from_json(*flat), name));
            if (cached.prepared->entities.empty())
            {
                if (g_warned.insert(prefab.guid()).second) { TAU_LOG_WARN("PREFAB", "{} holds no entities", name); }
                return nullptr;
            }

            cached_t& stored = g_cache[prefab.guid()] = std::move(cached);
            return stored.prepared.get();
        }

        // the placement composed with the root's own pose
        void place(ecs::registry_t& reg, ecs::entity_t root, const spawn_desc_t& desc)
        {
            if (!desc.position && !desc.rotation) { return; }
            transform_t* transform = reg.try_get<transform_t>(root);
            if (!transform) { return; }

            const ecs::entity_t parent = transform_system::parent(reg, root);
            if (desc.space == space_e::LOCAL || parent == ecs::NULL_ENTITY)
            {
                const vec3 position = desc.position.value_or(vec3{});
                const quat rotation = desc.rotation.value_or(quat{});
                transform->local_position = position + rotate(rotation, transform->local_position);
                transform->local_rotation = normalize(rotation * transform->local_rotation);
                return;
            }

            const vec3 position = desc.position ? *desc.position : transform_system::world_position(reg, parent);
            const quat rotation = desc.rotation ? *desc.rotation : transform_system::world_rotation(reg, parent);
            transform_system::set_world_pose(reg, root, position + rotate(rotation, transform->local_position),
                                             normalize(rotation * transform->local_rotation));
        }
    } // namespace

    entity_ref_t spawn(world_t& world, asset_t<prefab_t> prefab, const spawn_desc_t& desc)
    {
        const instantiate::prepared_t* prepared = prepared_of(world, prefab);
        if (!prepared)
        {
            if (!assets::get(prefab) && g_warned.insert(prefab.guid()).second)
            {
                TAU_LOG_ERROR("PREFAB", "Prefab {} is not loaded, nothing spawned", assets::path_of(prefab));
            }
            return {};
        }

        ecs::registry_t& reg = world.registry;
        u64_t root = desc.guid;
        if (root == 0 || guid_system::find(reg, root) != ecs::NULL_ENTITY)
        {
            if (root != 0)
            {
                TAU_LOG_WARN("PREFAB", "Guid {} is taken, the instance gets a new one", guid::to_string(root));
            }
            root = guid::generate();
        }

        g_guids.assign(prepared->entities.size(), root);
        for (std::size_t i = 1; i < g_guids.size(); i++)
        {
            g_guids[i] = prefab_data::part_id(root, prepared->entities[i].id);
            if (guid_system::find(reg, g_guids[i]) != ecs::NULL_ENTITY) { g_guids[i] = guid::generate(); }
        }

        ecs::entity_t parent = desc.parent;
        if (parent != ecs::NULL_ENTITY && !reg.valid(parent))
        {
            TAU_LOG_WARN("PREFAB", "The spawn's parent is gone, {} goes to the top level", assets::path_of(prefab));
            parent = ecs::NULL_ENTITY;
        }

        // spawning inside a hook of this spawn would reuse the scratch vectors
        std::vector<ecs::entity_t> created = std::move(g_created);
        instantiate::commit(world, *prepared, {.parent = parent, .first_off = !desc.enabled}, g_guids, created);

        for (std::size_t i = 0; i < created.size(); i++)
        {
            reg.emplace<prefab_part_t>(created[i], prefab_part_t{root, prepared->entities[i].id});
        }
        prefab_instance_t instance;
        instance.prefab = prefab;
        reg.emplace<prefab_instance_t>(created.front(), std::move(instance));
        place(reg, created.front(), desc);
        // below a parent: its parts without a transform go to the parent's scene; else all of it to the active one
        if (parent != ecs::NULL_ENTITY) { scene::detail::assign(world, created, scene::of(world, parent)); }

        const entity_ref_t out{&world, created.front()};
        g_created = std::move(created);
        return out;
    }

    bool prepare(world_t& world, asset_t<prefab_t> prefab) { return prepared_of(world, prefab) != nullptr; }

    void append_loose_parts(const world_t& world, std::span<const ecs::entity_t> roots, std::vector<ecs::entity_t>& out)
    {
        const ecs::registry_t& reg = world.registry;
        const auto* parts = reg.storage<prefab_part_t>();
        if (!parts || parts->empty() || roots.empty()) { return; }

        std::vector<std::pair<ecs::entity_t, u64_t>> loose;
        for (const auto [entity, part] : parts->each())
        {
            if (!reg.all_of<transform_t>(entity)) { loose.emplace_back(entity, part.instance); }
        }
        if (loose.empty()) { return; }

        // out may hold the roots: sorted first
        std::vector<ecs::entity_t> sorted(roots.begin(), roots.end());
        std::sort(sorted.begin(), sorted.end());
        for (const auto& [entity, instance] : loose)
        {
            // one among the roots is there already
            const ecs::entity_t root = guid_system::find(reg, instance);
            if (root == ecs::NULL_ENTITY || root == entity || !reg.all_of<prefab_instance_t>(root) ||
                std::binary_search(sorted.begin(), sorted.end(), entity))
            {
                continue;
            }
            for (ecs::entity_t at = root; at != ecs::NULL_ENTITY; at = transform_system::parent(reg, at))
            {
                if (std::binary_search(sorted.begin(), sorted.end(), at))
                {
                    out.push_back(entity);
                    break;
                }
            }
        }
    }
} // namespace tau::prefab
