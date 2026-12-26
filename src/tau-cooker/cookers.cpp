#include "cookers.h"

#include "tau-cooker/cache_manager.h"
#include "tau-cooker/font_cooker.h"
#include "tau-cooker/material_cooker.h"
#include "tau-cooker/model_cooker.h"
#include "tau-cooker/scene_cooker.h"
#include "tau-cooker/shader_cooker.h"
#include "tau-cooker/sound_cooker.h"
#include "tau-cooker/texture_cooker.h"
#include "tau/asset_sources.h"
#include "tau/assets/animation_format.h"
#include "tau/assets/data.h"
#include "tau/assets/font.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/material_format.h"
#include "tau/assets/mesh_format.h"
#include "tau/assets/model_format.h"
#include "tau/assets/prefab_format.h"
#include "tau/assets/scene_format.h"
#include "tau/assets/shader_format.h"
#include "tau/assets/sound.h"
#include "tau/assets/sound_format.h"
#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/physics/collision_mesh.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <meshoptimizer.h>
#include <optional>
#include <utility>

namespace tau::cooker
{
    namespace
    {
        namespace fs = std::filesystem;

        template <bool (*Fn)(const std::string&, const std::string&)>
        cook_result_t simple(const cook_env_t&, const std::string& in, const std::string& out)
        { return {Fn(in, out), true, {fs::path(in)}, {}}; }

        // the engine's function, wrapped: a dll import is no constant for the template
        bool cook_data(const std::string& in, const std::string& out) { return data::cook(in, out); }

        // where a missing source would be: as a dep it hashes 0 until the file appears, which recooks the dependent
        fs::path expected_source(const cook_env_t& env, const std::string& vfs_path)
        {
            const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(vfs_path);
            if (!parts) { return {}; }

            const std::vector<std::string>& dirs = parts->ns == env.name_space ? env.input_dirs : env.include_dirs;
            return dirs.empty() ? fs::path{} : fs::path(dirs.front()) / std::string(parts->rel);
        }

        model::context_t model_context(const cook_env_t& env, const std::string& in)
        {
            return {&env.import_defaults, vfs_of(env, in), [&env](const fs::path& file) { return vfs_of(env, file); }};
        }

        // prefab data by vfs path for flattening: model prefabs expanded from their model, the files read into deps
        scene::prefab_fn_t prefab_reader(const cook_env_t& env)
        {
            return [&env](const std::string& vfs_path, std::vector<fs::path>& prefab_deps) -> nlohmann::json
            {
                const auto missing = [&](const std::string& source)
                {
                    if (fs::path expected = expected_source(env, source); !expected.empty())
                    {
                        prefab_deps.push_back(std::move(expected));
                    }
                    return nlohmann::json(nlohmann::json::value_t::discarded);
                };

                if (const std::optional<assets::sub_asset_path_t> sub = assets::split_sub_asset(vfs_path))
                {
                    const fs::path model = resolve_source(env, std::string(sub->model));
                    if (model.empty()) { return missing(std::string(sub->model)); }

                    prefab_deps.push_back(model);
                    prefab_deps.emplace_back(asset_sources::meta_path(model.generic_string()));
                    nlohmann::json data = model::prefab_data(model.generic_string(), std::string(sub->name),
                                                             model_context(env, model.generic_string()));
                    return data.is_null() ? nlohmann::json(nlohmann::json::value_t::discarded) : data;
                }

                const fs::path source = resolve_source(env, vfs_path);
                if (source.empty()) { return missing(vfs_path); }

                prefab_deps.push_back(source);
                std::ifstream file(source);
                return nlohmann::json::parse(file, nullptr, false);
            };
        }

        cook_result_t scene_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            std::vector<fs::path> deps = {fs::path(in)};
            const bool ok = scene::cook_scene(in, out, prefab_reader(env), deps);
            return {ok, true, std::move(deps), {}};
        }

        cook_result_t prefab_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            std::vector<fs::path> deps = {fs::path(in)};
            const bool ok = scene::cook_prefab(in, out, prefab_reader(env), deps);
            return {ok, true, std::move(deps), {}};
        }

        template <typename Asset, typename Settings>
        Settings settings_of(const cook_env_t& env, const std::string& in)
        {
            return import_settings::resolve_as<Settings>(get_type_id<Asset>(), env.import_defaults,
                                                         asset_sources::read_meta(in), {});
        }

        cook_result_t texture_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            const texture_import_t settings = settings_of<texture_t, texture_import_t>(env, in);
            cook_result_t result{false, true, {fs::path(in)}, {}};
            std::string normals;
            if (settings.kind == texture_kind_e::DATA && settings.normal_map.is_valid())
            {
                const std::string vfs_path = assets::path_of(settings.normal_map);
                const fs::path source = resolve_source(env, vfs_path);
                // a sub asset of a model or a missing file: nothing to read
                if (source.empty())
                {
                    TAU_LOG_WARN("TEXTURE_COOKER",
                                 "{}: its normal map '{}' is no file here, its roughness stays as it is", in, vfs_path);
                }
                normals = source.generic_string();
                if (fs::path dep = source.empty() ? expected_source(env, vfs_path) : source; !dep.empty())
                {
                    result.deps.push_back(std::move(dep));
                }
            }
            result.ok = texture::cook_texture(in, out, settings, normals, env.threads);
            return result;
        }

        nlohmann::json texture_prepare(const cook_env_t& env, const std::string& in)
        { return texture::prepare_meta(in, env.import_defaults); }

        u64 texture_working_set(const cook_env_t& env, const std::string& in)
        {
            const texture_import_t settings = settings_of<texture_t, texture_import_t>(env, in);
            const bool normals = settings.kind == texture_kind_e::DATA && settings.normal_map.is_valid();
            return texture::working_set(
                in, settings,
                normals ? resolve_source(env, assets::path_of(settings.normal_map)).generic_string() : "");
        }

        cook_result_t model_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            cook_result_t result{false, true, {fs::path(in)}, {}};
            result.ok = model::cook(in, out, model_context(env, in), result.outputs, result.deps);
            return result;
        }

        nlohmann::json model_prepare(const cook_env_t& env, const std::string& in)
        { return model::prepare_meta(in, model_context(env, in)); }

        std::vector<std::pair<std::string, u64>> model_list(const cook_env_t& env, const std::string& in)
        {
            std::vector<std::pair<std::string, u64>> out;
            for (const model::output_t& output : model::list_outputs(in, model_context(env, in)))
            {
                out.emplace_back(output.name, output.guid);
            }
            return out;
        }

        std::string model_other_settings(const cook_env_t& env)
        {
            return import_settings::fingerprint(get_type_id<texture_t>(), env.import_defaults, nlohmann::json::object(),
                                                {});
        }

        std::string texture_identity() { return "texture" + std::to_string(texture::COOK_VERSION); }

        cook_result_t sound_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            return {
                sound::cook_sound(in, out, settings_of<sound_t, sound_import_t>(env, in)), true, {fs::path(in)}, {}};
        }

        u64 sound_working_set(const cook_env_t&, const std::string& in) { return sound::working_set(in); }

        std::string sound_identity()
        { return "sound" + std::to_string(TAU_SOUND_VERSION) + "." + std::to_string(sound::COOK_VERSION); }

        cook_result_t font_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            return {font::cook_font(in, out, settings_of<font_t, font_import_t>(env, in), env.threads),
                    true,
                    {fs::path(in)},
                    {}};
        }

        std::string font_identity()
        { return "font" + std::to_string(TAU_FONT_VERSION) + "." + std::to_string(font::COOK_VERSION); }

        std::string lut_identity() { return "lut" + std::to_string(texture::LUT_COOK_VERSION); }

        // meshes, skeletons, clips, materials, collision meshes (Jolt's own format), the prefab and embedded textures
        std::string model_identity()
        {
            return "model" + std::to_string(TAU_MODEL_VERSION) + "." + std::to_string(model::COOK_VERSION) + ".mesh" +
                   std::to_string(TAU_MESH_VERSION) + ".skel" + std::to_string(TAU_SKELETON_VERSION) + ".clip" +
                   std::to_string(TAU_CLIP_VERSION) + ".mat" + std::to_string(TAU_MATERIAL_VERSION) + ".scene" +
                   std::to_string(TAU_SCENE_VERSION) + ".prefab" + std::to_string(TAU_PREFAB_VERSION) + ".meshopt-" +
                   std::to_string(MESHOPTIMIZER_VERSION) + ".collision" + std::to_string(TAU_COLLISION_VERSION) +
                   ".jolt-" + std::to_string(physics::jolt_version()) + "." + texture_identity();
        }

        std::string material_identity() { return "material" + std::to_string(TAU_MATERIAL_VERSION); }

        // model prefabs are expanded from the model source
        std::string scene_identity() { return "scene" + std::to_string(TAU_SCENE_VERSION) + "." + model_identity(); }

        // nested prefabs are expanded too, model prefabs among them
        std::string prefab_identity() { return "prefab" + std::to_string(TAU_PREFAB_VERSION) + "." + scene_identity(); }

        // data assets write the scene value format
        std::string values_identity() { return "values" + std::to_string(TAU_SCENE_VERSION); }

        struct entry_t
        {
            std::string_view key;
            cooker_t cooker;
        };

        constexpr entry_t COOKERS[] = {
            // cooked in one batch per run, see cook_shaders in main.cpp
            {"shader",   {.identity = &shader::identity}                                                             },
            {"model",
             {.cook = &model_asset,
              .prepare = &model_prepare,
              .list = &model_list,
              .other_settings = &model_other_settings,
              .identity = &model_identity}                                                                           },
            {"material", {.cook = &simple<&material::cook_material>, .identity = &material_identity}                 },
            {"scene",    {.cook = &scene_asset, .identity = &scene_identity}                                         },
            {"prefab",   {.cook = &prefab_asset, .identity = &prefab_identity}                                       },
            {"data",     {.cook = &simple<&cook_data>, .identity = &values_identity}                                 },
            {"lut",      {.cook = &simple<&texture::cook_lut>, .identity = &lut_identity}                            },
            {"sound",
             {.cook = &sound_asset, .identity = &sound_identity, .parallel = true, .working_set = &sound_working_set}},
            {"font",     {.cook = &font_asset, .identity = &font_identity, .parallel = true}                         },
            {"texture",
             {.cook = &texture_asset,
              .prepare = &texture_prepare,
              .identity = &texture_identity,
              .parallel = true,
              .working_set = &texture_working_set}                                                                   },
        };
    } // namespace

    cooker_t cooker_for(std::string_view type_key)
    {
        for (const entry_t& entry : COOKERS)
        {
            if (entry.key == type_key) { return entry.cooker; }
        }
        return {};
    }

    bool take_turn(os::file_lock_t& turn, bool wait)
    {
        std::error_code ec;
        const fs::path path = fs::temp_directory_path(ec) / "tau-cooker.lock";
        // no lock to be had (logged): cook anyway
        return os::lock_file(path, wait, turn) != os::lock_result_e::BUSY;
    }

    u64 memory_budget()
    {
        constexpr u64 MIN_BUDGET = 1ull << 30;
        const u64 available = os::available_memory();
        return available == 0 ? UINT64_MAX : std::max(available / 3 * 2, MIN_BUDGET);
    }

    std::filesystem::path resolve_source(const cook_env_t& env, const std::string& vfs_path)
    {
        const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(vfs_path);
        if (!parts) { return {}; }

        const std::string rel(parts->rel);
        for (const std::string& dir : parts->ns == env.name_space ? env.input_dirs : env.include_dirs)
        {
            const fs::path candidate = fs::path(dir) / rel;
            if (fs::exists(candidate)) { return candidate; }
        }
        return {};
    }

    std::string vfs_of(const cook_env_t& env, const fs::path& file)
    {
        std::error_code ec;
        const fs::path canonical = fs::weakly_canonical(file, ec);
        for (const std::string& dir : env.input_dirs)
        {
            const std::string rel = fs::relative(canonical, fs::weakly_canonical(dir, ec), ec).generic_string();
            if (!ec && !rel.empty() && rel != "." && !rel.starts_with(".."))
            {
                return vfs::asset_path(env.name_space, rel);
            }
        }
        return {};
    }
} // namespace tau::cooker
