#include "prefab.h"

#include "tau/assets/scene_format.h"
#include "tau/log.h"
#include "tau/prefab_data.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace tau
{
    namespace
    {
        std::atomic<u32_t> g_generation{1};

        void load_ref(u64_t type_id, const nlohmann::json& ref, std::vector<asset_handle_t>& out)
        {
            const std::string path =
                assets::resolve(serialization::detail::ref_guid(ref), serialization::detail::ref_path(ref));
            if (type_id == 0 || path.empty()) { return; }
            const asset_handle_t handle = assets::load_ref(type_id, path);
            if (handle.is_valid()) { out.push_back(handle); }
        }

        u64_t type_of(const nlohmann::json& ref)
        {
            const nlohmann::json key = ref.value("t", nlohmann::json{});
            const asset_type_t* type = key.is_string() ? assets::type_by_key(key.get<std::string>()) : nullptr;
            return type ? type->id : 0;
        }

        // every asset ref in tagged values, any depth (components, instance overrides)
        void collect_refs(const nlohmann::json& value, std::vector<asset_handle_t>& out)
        {
            if (value.is_array())
            {
                for (const nlohmann::json& element : value) { collect_refs(element, out); }
                return;
            }
            if (!value.is_object()) { return; }

            const auto ty = value.find("ty");
            const auto v = value.find("v");
            if (ty != value.end() && v != value.end() && ty->is_number_integer() && v->is_object())
            {
                const auto type = static_cast<scene_value_type_e>(ty->get<i64_t>());
                if (type == scene_value_type_e::ASSET_REF)
                {
                    load_ref(type_of(*v), *v, out);
                    return;
                }
                if (type == scene_value_type_e::ASSET_REF_LIST)
                {
                    const u64_t type_id = type_of(*v);
                    for (const nlohmann::json& ref : v->value("e", nlohmann::json::array()))
                    {
                        load_ref(type_id, ref, out);
                    }
                    return;
                }
            }
            for (const auto& [key, child] : value.items()) { collect_refs(child, out); }
        }
    } // namespace

    std::optional<prefab_t> asset_loader_t<prefab_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        nlohmann::json data = nlohmann::json::from_cbor(bytes, true, false);
        if (data.is_discarded() || !serialization::check_entities(data, path) ||
            !data.value("entities", nlohmann::json{}).is_array())
        {
            TAU_LOG_ERROR("PREFAB", "Not a prefab, recook: {}", path);
            return std::nullopt;
        }

        prefab_t prefab{std::move(data)};
        for (const nlohmann::json& entity : prefab.data["entities"])
        {
            if (prefab_data::is_instance_entry(entity) && entity["prefab"].is_object())
            {
                load_ref(get_type_id<prefab_t>(), entity["prefab"], prefab.refs);
            }
            collect_refs(entity, prefab.refs);
        }
        std::sort(prefab.refs.begin(), prefab.refs.end(),
                  [](const asset_handle_t& a, const asset_handle_t& b) { return a.guid < b.guid; });
        prefab.refs.erase(std::unique(prefab.refs.begin(), prefab.refs.end()), prefab.refs.end());

        prefab.generation = g_generation.fetch_add(1, std::memory_order_relaxed);
        return prefab;
    }

    void asset_loader_t<prefab_t>::deps(const prefab_t& prefab, std::vector<asset_handle_t>& out)
    { out.insert(out.end(), prefab.refs.begin(), prefab.refs.end()); }
} // namespace tau
