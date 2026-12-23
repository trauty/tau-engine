#include "tau-cooker/graph_kernels.h"

#include "tau/assets/data.h"
#include "tau/log.h"
#include "tau/nameof.h"
#include "tau/os.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/reflection.h"

#include "json/json.hpp"
#include <algorithm>
#include <exception>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>

namespace tau::cooker::graphs
{
    namespace
    {
        namespace fs = std::filesystem;
        namespace compile = particles::detail;

        std::string read_text(const fs::path& path)
        {
            std::ifstream file(path, std::ios::binary);
            return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        }

        // by path
        std::vector<fs::path> files_under(const std::string& dir, std::string_view extension)
        {
            std::vector<fs::path> out;
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) { return out; }
            for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
            {
                if (it->is_regular_file(ec) && it->path().extension() == extension) { out.push_back(it->path()); }
            }
            std::ranges::sort(out);
            return out;
        }

        // a reference decoded would load its asset
        void drop_refs(std::vector<scene_property_t>& fields)
        {
            std::erase_if(fields, [](const scene_property_t& p) { return p.type == scene_value_type_e::ASSET_REF; });
            for (scene_property_t& p : fields) { drop_refs(p.children); }
        }

        bool read_effect(const fs::path& path, const std::string& text, particle_effect_t& out)
        {
            const nlohmann::json source = nlohmann::json::parse(text, nullptr, false);
            const std::string_view type = type_key<particle_effect_t>();
            // cooking the asset itself logs what is wrong with it
            if (!source.is_object() || source.value("type", nlohmann::json{}) != type) { return false; }
            std::vector<scene_property_t> fields = data::parse_fields(source.value("fields", nlohmann::json::object()));
            drop_refs(fields);
            return data::decode(reflection::type_hash<particle_effect_t>(), &out, fields, path.generic_string());
        }

        std::string folder(const cook_env_t& env) { return env.generated_dir + "/particles"; }
    } // namespace

    std::vector<std::string> node_files(const cook_env_t& env)
    {
        std::vector<std::string> out;
        std::vector<std::string> dirs = env.include_dirs;
        dirs.insert(dirs.end(), env.input_dirs.begin(), env.input_dirs.end());
        for (const std::string& dir : dirs)
        {
            for (const fs::path& path : files_under(dir, ".slang"))
            {
                // one only in a comment costs a look at the file
                if (read_text(path).find("[ParticleNode(") != std::string::npos)
                {
                    out.push_back(path.generic_string());
                }
            }
        }
        return out;
    }

    bool generate(const cook_env_t& env, const nodes::library_t& library, const std::vector<fs::path>& named, bool all,
                  std::vector<kernels_t>& out)
    {
        out.clear();
        bool ok = true;
        for (const std::string& dir : env.input_dirs)
        {
            for (const fs::path& path : files_under(dir, ".data"))
            {
                const std::string text = read_text(path);
                if (text.find(type_key<particle_effect_t>()) == std::string::npos) { continue; }
                particle_effect_t effect;
                try
                {
                    if (!read_effect(path, text, effect)) { continue; }
                }
                catch (const std::exception& e)
                {
                    TAU_LOG_ERROR("PARTICLES", "{}: {}", path.generic_string(), e.what());
                    continue;
                }

                const bool is_named = std::ranges::find(named, path) != named.end();
                for (u32 i = 0; i < effect.emitters.size(); i++)
                {
                    if (!effect.emitters[i].has_steps()) { continue; }
                    const compile::compiled_t code = compile::compile(effect, i, library);
                    for (const compile::issue_t& issue : code.issues)
                    {
                        if (!all && !is_named) { break; }
                        // no failure of the cook: a graph saved half done is an everyday thing
                        TAU_LOG_WARN("PARTICLES", "{}, emitter {}, node {}: {}", path.generic_string(),
                                     effect.emitters[i].name, issue.node, issue.text);
                    }
                    if (code.source.empty()) { continue; }

                    const auto same = std::ranges::find(out, code.plan.hash, &kernels_t::hash);
                    if (same != out.end())
                    {
                        same->named = same->named || is_named;
                        continue;
                    }
                    kernels_t k = {.hash = code.plan.hash,
                                   .source = folder(env) + "/" + assets::guid_text(code.plan.hash) + ".slang",
                                   .vfs_path = compile::kernels_path(env.name_space, code.plan.hash),
                                   .effect = path,
                                   .named = is_named};
                    std::error_code ec;
                    if ((!fs::exists(k.source, ec) || read_text(k.source) != code.source) &&
                        !os::write_file_atomic(k.source, code.source))
                    {
                        ok = false;
                        continue;
                    }
                    out.push_back(std::move(k));
                }
            }
        }
        return ok;
    }

    void sweep(const cook_env_t& env, const std::vector<kernels_t>& used)
    {
        for (const fs::path& path : files_under(folder(env), ".slang"))
        {
            if (std::ranges::find(used, path.generic_string(), &kernels_t::source) != used.end()) { continue; }
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
} // namespace tau::cooker::graphs
