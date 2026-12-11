#include "cookers.h"

#include "slang-tag-version.h"
#include "tau-cooker/cache_manager.h"
#include "tau-cooker/material_cooker.h"
#include "tau-cooker/model_cooker.h"
#include "tau-cooker/scene_cooker.h"
#include "tau-cooker/shader_cooker.h"
#include "tau-cooker/texture_cooker.h"
#include "tau/asset_sources.h"
#include "tau/assets/animation_format.h"
#include "tau/assets/data.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/material_format.h"
#include "tau/assets/mesh_format.h"
#include "tau/assets/model_format.h"
#include "tau/assets/prefab_format.h"
#include "tau/assets/scene_format.h"
#include "tau/assets/shader_format.h"
#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/physics/collision_mesh.h"
#include "tau/vfs.h"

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

        cook_result_t shader_asset(const cook_env_t& env, const std::string& in, const std::string& out)
        {
            std::vector<std::string> dirs = env.input_dirs;
            dirs.insert(dirs.end(), env.include_dirs.begin(), env.include_dirs.end());
            if (!env.generated_dir.empty()) { dirs.push_back(env.generated_dir); }

            std::vector<fs::path> deps;
            std::string class_name;
            bool class_shaded = false;
            shader::cook_status_e status = shader::cook_shader(
                in, out, dirs, deps,
                {.out_class = &class_name, .out_shaded = &class_shaded, .classes = &env.class_order});
            if (deps.empty()) { deps.emplace_back(in); }

            // the scan that built the class list and the compiler agree
            std::error_code ec;
            const auto listed = env.class_names.find(fs::weakly_canonical(in, ec).generic_string());
            const cook_env_t::scanned_class_t scanned =
                listed != env.class_names.end() ? listed->second : cook_env_t::scanned_class_t{};
            if (status != shader::cook_status_e::FAILED && scanned.name != class_name)
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "{}: the class scan found [MaterialClass] '{}', the compiler '{}'. Keep the attribute "
                              "right before its struct, outside macros",
                              in, scanned.name, class_name);
                status = shader::cook_status_e::FAILED;
            }
            else if (status != shader::cook_status_e::FAILED && scanned.shaded != class_shaded)
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "{}: the class scan {} IShadedClass in '{}'s interface list, the compiler {}. Name it "
                              "in the struct's own declaration",
                              in, scanned.shaded ? "found" : "did not find", class_name,
                              class_shaded ? "does implement it" : "does not");
                status = shader::cook_status_e::FAILED;
            }

            return {
                status != shader::cook_status_e::FAILED, status == shader::cook_status_e::COOKED, std::move(deps), {}};
        }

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
            return {texture::cook_texture(in, out, settings_of<texture_t, texture_import_t>(env, in), env.threads),
                    true,
                    {fs::path(in)},
                    {}};
        }

        nlohmann::json texture_prepare(const cook_env_t& env, const std::string& in)
        { return texture::prepare_meta(in, env.import_defaults); }

        u64 texture_working_set(const cook_env_t& env, const std::string& in)
        { return texture::working_set(in, settings_of<texture_t, texture_import_t>(env, in)); }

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

        std::string shader_identity()
        {
            return "shader" + std::to_string(TAU_SHADER_VERSION) + (COOK_SHADER_DEBUG ? ".debug" : "") + ".slang-" +
                   SLANG_TAG_VERSION;
        }

        std::string texture_identity() { return "texture" + std::to_string(texture::COOK_VERSION); }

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
            {"shader",   {.cook = &shader_asset, .identity = &shader_identity}                      },
            {"model",
             {.cook = &model_asset,
              .prepare = &model_prepare,
              .list = &model_list,
              .other_settings = &model_other_settings,
              .identity = &model_identity}                                                          },
            {"material", {.cook = &simple<&material::cook_material>, .identity = &material_identity}},
            {"scene",    {.cook = &scene_asset, .identity = &scene_identity}                        },
            {"prefab",   {.cook = &prefab_asset, .identity = &prefab_identity}                      },
            {"data",     {.cook = &simple<&cook_data>, .identity = &values_identity}                },
            {"lut",      {.cook = &simple<&texture::cook_lut>, .identity = &lut_identity}           },
            {"texture",
             {.cook = &texture_asset,
              .prepare = &texture_prepare,
              .identity = &texture_identity,
              .parallel = true,
              .working_set = &texture_working_set}                                                  },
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
