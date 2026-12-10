#include "scene_cooker.h"

#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/prefab_data.h"
#include "tau/serialization.h"

#include "json/json.hpp"
#include <fstream>
#include <unordered_map>

namespace tau::cooker::scene
{
    namespace
    {
        nlohmann::json read_json(const std::string& path, const char* what)
        {
            std::ifstream file(path);
            if (!file.is_open())
            {
                TAU_LOG_ERROR("SCENE_COOKER", "Failed to open {}: {}", what, path);
                return nlohmann::json::value_t::discarded;
            }

            nlohmann::json data = nlohmann::json::parse(file, nullptr, false);
            if (data.is_discarded()) { TAU_LOG_ERROR("SCENE_COOKER", "{} is not valid JSON: {}", what, path); }
            return data;
        }

        // flat prefab data read through prefab (each once), a prefab missing or not valid logged
        tau::prefab_data::lookup_t prefab_lookup(const prefab_fn_t& prefab, std::vector<std::filesystem::path>& deps,
                                                 std::unordered_map<std::string, nlohmann::json>& prefabs)
        {
            return tau::prefab_data::flattening(
                [&](asset_guid_t guid, const std::string& path) -> const nlohmann::json*
                {
                    const std::string vfs_path = tau::assets::resolve(guid, path);
                    if (vfs_path.empty()) { return nullptr; }

                    auto [it, inserted] = prefabs.try_emplace(vfs_path);
                    if (inserted)
                    {
                        it->second = prefab(vfs_path, deps);
                        if (it->second.is_discarded() || !tau::serialization::check_entities(it->second, vfs_path))
                        {
                            TAU_LOG_ERROR("SCENE_COOKER", "Prefab {} is missing or not valid", vfs_path);
                            it->second = nlohmann::json::value_t::discarded;
                        }
                    }
                    return it->second.is_object() ? &it->second : nullptr;
                });
        }
    } // namespace

    bool cook_scene(const std::string& input_path, const std::string& output_path, const prefab_fn_t& prefab,
                    std::vector<std::filesystem::path>& deps)
    {
        TAU_LOG_INFO("SCENE_COOKER", "Cooking scene: {} -> {}", input_path, output_path);

        nlohmann::json scene_json = read_json(input_path, "scene");
        if (scene_json.is_discarded() || !tau::serialization::check_entities(scene_json, input_path)) { return false; }

        // nested prefabs read here too, so they land in deps
        std::unordered_map<std::string, nlohmann::json> prefabs;
        const tau::prefab_data::lookup_t lookup = prefab_lookup(prefab, deps, prefabs);
        const tau::scene_t scene = tau::serialization::scene_from_json(tau::prefab_data::expand(scene_json, lookup));

        return tau::serialization::write_scene_binary(scene, output_path);
    }

    bool cook_prefab(const std::string& input_path, const std::string& output_path, const prefab_fn_t& prefab,
                     std::vector<std::filesystem::path>& deps)
    {
        TAU_LOG_INFO("SCENE_COOKER", "Cooking prefab: {} -> {}", input_path, output_path);

        nlohmann::json data = read_json(input_path, "prefab");
        if (data.is_discarded() || !tau::serialization::check_entities(data, input_path)) { return false; }
        if (!data.value("entities", nlohmann::json{}).is_array() || data["entities"].empty())
        {
            TAU_LOG_ERROR("SCENE_COOKER", "A prefab needs an entities array with its root first: {}", input_path);
            return false;
        }

        std::unordered_map<std::string, nlohmann::json> prefabs;
        const tau::prefab_data::built_t built = tau::prefab_data::build(data, prefab_lookup(prefab, deps, prefabs));
        return os::write_file_atomic(output_path,
                                     tau::serialization::encode_prefab(built.assets, built.nested, built.flat, data));
    }
} // namespace tau::cooker::scene
