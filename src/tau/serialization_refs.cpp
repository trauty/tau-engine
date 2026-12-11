#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/components/prefab.h"
#include "tau/guid_json.h"
#include "tau/reflection_visit.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"

#include <algorithm>
#include <span>
#include <tuple>
#include <unordered_set>
#include <vector>

// queries and edits over saved or live data: refs, duplicates, assets, unknown keys
namespace tau::serialization
{
    using namespace detail;

    namespace
    {
        void remap_guid(nlohmann::json& value, const std::unordered_map<u64, u64>& new_guids)
        {
            const auto it = new_guids.find(guid::from_json(value));
            if (it != new_guids.end()) { value = guid::to_json(it->second); }
        }

    } // namespace

    void remap_entity_refs(nlohmann::json& value, const std::unordered_map<u64, u64>& new_guids)
    {
        if (value.is_array())
        {
            for (nlohmann::json& element : value) { remap_entity_refs(element, new_guids); }
            return;
        }
        if (!value.is_object()) { return; }

        const auto type = value.find("ty");
        if (type != value.end() && value.contains("v") && type->is_number() &&
            type->get<u8>() == static_cast<u8>(scene_value_type_e::ENTITY))
        {
            remap_guid(value["v"], new_guids);
            return;
        }

        for (auto& [key, child] : value.items()) { remap_entity_refs(child, new_guids); }
    }

    void duplicate_entities(tau::world_t& world, std::span<const tau::ecs::entity_t> entities,
                            const std::unordered_map<u64, u64>& new_guids)
    {
        std::vector<nlohmann::json> states = serialize_entities(world, entities);
        std::vector<entity_state_t> batch;

        for (nlohmann::json& state : states)
        {
            remap_guid(state["id"], new_guids);
            if (state.contains("parent")) { remap_guid(state["parent"], new_guids); }
            if (state.contains("next")) { remap_guid(state["next"], new_guids); }
            remap_entity_refs(state["components"], new_guids);

            // copied instance is new, part without its root is plain
            if (state.contains("prefab_part"))
            {
                if (new_guids.contains(guid::from_json(state["prefab_part"].value("instance", nlohmann::json{}))))
                {
                    remap_guid(state["prefab_part"]["instance"], new_guids);
                }
                else
                {
                    state.erase("prefab_part");
                }
            }

            batch.push_back({guid::from_json(state["id"]), &state});
        }

        apply_entities(world, batch);
    }

    namespace
    {
        // the leaves holding an entity (entities) or an asset somewhere, not_saved ones too
        void leaves_holding(const tau::reflection::type_t& type, bool entities,
                            std::vector<const tau::reflection::leaf_t*>& out)
        {
            out.clear();
            for (const tau::reflection::leaf_t& leaf : type.leaves)
            {
                const tau::reflection::type_t& leaf_type = *leaf.field->type;
                if (entities ? leaf_type.holds_entities : leaf_type.holds_assets) { out.push_back(&leaf); }
            }
        }

        // a value naming one of the targets
        struct referrer_search_t
        {
            static constexpr bool ALL_FIELDS = true;

            const std::unordered_set<tau::ecs::entity_t>& targets;
            bool found = false;

            bool entity(tau::ecs::entity_t entity)
            {
                found = found || targets.contains(entity);
                return true;
            }
            bool done() const { return found; }
        };
    } // namespace

    std::vector<tau::ecs::entity_t> find_referrers(tau::world_t& world, std::span<const tau::ecs::entity_t> targets)
    {
        const std::unordered_set<tau::ecs::entity_t> target_set(targets.begin(), targets.end());
        const std::unordered_map<u32, pool_type_t> by_pool = component_types_by_pool();

        std::unordered_set<tau::ecs::entity_t> found;
        std::vector<const tau::reflection::leaf_t*> leaves;
        for (auto [pool_id, pool] : world.registry.storage())
        {
            const auto type_it = by_pool.find(static_cast<u32>(pool_id));
            if (type_it == by_pool.end() || !type_it->second.type->holds_entities) { continue; }
            leaves_holding(*type_it->second.type, true, leaves);

            for (tau::ecs::entity_t entity : pool)
            {
                if (target_set.contains(entity) || found.contains(entity)) { continue; }

                const void* instance = pool.value(entity);
                if (!instance) { continue; }
                referrer_search_t search{target_set};
                for (const tau::reflection::leaf_t* leaf : leaves)
                {
                    tau::reflection::visit_leaf(*leaf, instance, search);
                    if (search.found) { break; }
                }
                if (search.found) { found.insert(entity); }
            }
        }

        return {found.begin(), found.end()};
    }

    nlohmann::json asset_ref(asset_handle_t handle)
    {
        const std::string path = tau::assets::path_of(handle);
        const asset_guid_t guid = handle.is_valid() && tau::assets::guid_of(path) == handle.guid ? handle.guid : 0;
        return {
            {"g", tau::assets::guid_text(guid)},
            {"p", path                        },
        };
    }

    namespace
    {
        // the assets a value holds: what a component was given at run time stays loaded
        struct asset_collector_t
        {
            static constexpr bool ALL_FIELDS = true;

            std::vector<asset_handle_t>& out;

            bool asset(const tau::reflection::type_t&, asset_handle_t handle)
            {
                if (handle.is_valid()) { out.push_back(handle); }
                return true;
            }

            bool asset_list(const tau::reflection::type_t&, std::span<const asset_handle_t> handles)
            {
                for (const asset_handle_t handle : handles)
                {
                    if (handle.is_valid()) { out.push_back(handle); }
                }
                return true;
            }
        };
    } // namespace

    void collect_asset_refs(tau::world_t& world, std::vector<asset_handle_t>& out)
    {
        // pools of components that are off too: their assets stay loaded for when they come back
        const std::unordered_map<u32, pool_type_t> by_pool = component_types_by_pool();

        std::vector<const tau::reflection::leaf_t*> leaves;
        asset_collector_t collector{out};
        for (auto [pool_id, pool] : world.registry.storage())
        {
            const auto type_it = by_pool.find(static_cast<u32>(pool_id));
            if (type_it == by_pool.end() || !type_it->second.type->holds_assets) { continue; }
            leaves_holding(*type_it->second.type, false, leaves);

            for (tau::ecs::entity_t entity : pool)
            {
                const void* instance = pool.value(entity);
                if (!instance) { continue; }
                for (const tau::reflection::leaf_t* leaf : leaves)
                {
                    tau::reflection::visit_leaf(*leaf, instance, collector);
                }
            }
        }

        for (auto [entity, instance] : world.registry.view<prefab_instance_t>().each())
        {
            if (!instance.prefab.is_valid()) { continue; }
            out.push_back(instance.prefab);
        }
    }

    namespace
    {
        void unknown_fields(const tau::reflection::type_t& type, const std::vector<scene_property_t>& props,
                            const std::string& component, const std::string& prefix, std::vector<unknown_key_t>& out)
        {
            // as apply_fields reads them: moved / dropped fields are known
            if (!tau::reflection::field_moves(type.hash).empty())
            {
                std::vector<scene_property_t> moved = props;
                if (migrate_fields(type.hash, moved))
                {
                    unknown_fields(type, moved, component, prefix, out);
                    return;
                }
            }

            for (const scene_property_t& prop : props)
            {
                // a component's own flag, not a field
                if (prefix.empty() && prop.prop_hash == detail::ENABLED_HASH) { continue; }
                const std::string key = prefix + describe_key(prop.prop_name, prop.prop_hash);
                const tau::reflection::field_t* field = type.field(prop.prop_hash);
                if (!field) { out.push_back({component, key}); }
                else if (prop.enum_name != 0 && field->type->kind == tau::reflection::kind_e::ENUM &&
                         !field->type->enumerators.empty() && !field->type->enumerator_of(prop.enum_name))
                {
                    out.push_back({component, key, describe_key(prop.str, prop.enum_name)});
                }
                else if (prop.type == scene_value_type_e::STRUCT)
                {
                    unknown_fields(*field->type, prop.children, component, key + ".", out);
                }
            }
        }
    } // namespace

    std::vector<unknown_key_t> unknown_keys(const scene_t& scene)
    {
        std::vector<unknown_key_t> out;
        for (const scene_entity_t& entity : scene.entities)
        {
            for (const scene_component_t& comp : entity.components)
            {
                const std::string component = describe_key(comp.type_name, comp.type_hash);
                const tau::reflection::type_t* type = tau::reflection::find(comp.type_hash);
                if (!type) { out.push_back({component, {}}); }
                else
                {
                    unknown_fields(*type, comp.properties, component, {}, out);
                }
            }
        }

        std::sort(
            out.begin(), out.end(), [](const unknown_key_t& a, const unknown_key_t& b)
            { return std::tie(a.component, a.field, a.enum_value) < std::tie(b.component, b.field, b.enum_value); });
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
} // namespace tau::serialization
