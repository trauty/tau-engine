#include "cache_manager.h"

#include "tau/log.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

namespace tau::cooker
{
    void asset_cache_t::load()
    {
        if (std::filesystem::exists(path))
        {
            std::ifstream in(path);
            if (in.is_open()) { in >> data; }
        }
    }

    void asset_cache_t::save()
    {
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        std::ofstream out(path);
        out << data.dump(4);
    }

    std::string asset_cache_t::combined_dep_hash(const std::vector<std::filesystem::path>& deps,
                                                 const std::string& identity, const std::string& settings,
                                                 file_hashes_t* read, const file_hashes_t* before, bool* changed)
    {
        std::string combined_hash = std::to_string(COOKER_VERSION) + "." + identity;
        if (!settings.empty())
        {
            combined_hash += "_s" + std::to_string(XXH3_64bits(settings.data(), settings.size()));
        }
        for (const std::filesystem::path& dep : deps)
        {
            const u64_t hash = hash_file(dep);
            combined_hash += "_" + std::to_string(hash);
            if (read != nullptr) { (*read)[dep.generic_string()] = hash; }
            if (before == nullptr || changed == nullptr) { continue; }
            const auto it = before->find(dep.generic_string());
            if (it != before->end() && it->second != hash) { *changed = true; }
        }
        return combined_hash;
    }

    bool asset_cache_t::needs_cooking(const std::string& out_path, const std::vector<std::filesystem::path>& deps,
                                      const std::string& identity, const std::string& settings, file_hashes_t* before)
    {
        const auto it = data.find(out_path);
        const bool known = it != data.end() && it->is_object();

        // prefer the deps the last cook recorded over the caller's guess
        std::vector<std::filesystem::path> effective = deps;
        if (known && it->contains("deps") && (*it)["deps"].is_array())
        {
            effective.clear();
            for (const nlohmann::json& dep : (*it)["deps"]) { effective.emplace_back(dep.get<std::string>()); }
        }

        // hashed before the early outs when the caller keeps them
        const std::string hash =
            before != nullptr || known ? combined_dep_hash(effective, identity, settings, before) : std::string{};
        if (!known || !std::filesystem::exists(out_path)) { return true; }

        for (const std::string& output : outputs_of(out_path))
        {
            if (!std::filesystem::exists(output)) { return true; }
        }

        return it->value("hash", std::string{}) != hash;
    }

    std::vector<std::string> asset_cache_t::outputs_of(const std::string& out_path) const
    {
        std::vector<std::string> out;
        const auto it = data.find(out_path);
        if (it == data.end() || !it->is_object() || !it->contains("outputs")) { return out; }
        for (const nlohmann::json& output : (*it)["outputs"])
        {
            if (output.is_string()) { out.push_back(output.get<std::string>()); }
        }
        return out;
    }

    void asset_cache_t::update_cache(const std::string& out_path, const std::vector<std::filesystem::path>& deps,
                                     const std::string& identity, const std::string& source_path,
                                     const std::string& settings, const std::vector<std::filesystem::path>& outputs,
                                     const file_hashes_t* before)
    {
        if (outputs.empty())
        {
            if (data.contains(out_path) && data[out_path].is_object()) { data[out_path].erase("outputs"); }
        }
        else
        {
            nlohmann::json list = nlohmann::json::array();
            for (const std::filesystem::path& output : outputs) { list.push_back(output.generic_string()); }
            data[out_path]["outputs"] = std::move(list);
        }

        nlohmann::json dep_list = nlohmann::json::array();
        for (const std::filesystem::path& dep : deps) { dep_list.push_back(dep.generic_string()); }

        // an input edited while it cooked: the output may hold either content
        bool changed = false;
        const std::string hash = combined_dep_hash(deps, identity, settings, nullptr, before, &changed);
        if (changed)
        {
            TAU_LOG_WARN("ASSET_COOKER", "An input of {} changed while it cooked, it cooks again next run", out_path);
        }
        data[out_path]["hash"] = changed ? std::string{} : hash;
        data[out_path]["deps"] = std::move(dep_list);
        if (!source_path.empty()) { data[out_path]["source"] = source_path; }
    }

    size_t asset_cache_t::retain_only(const std::unordered_set<std::string>& keys)
    {
        std::vector<std::string> stale;
        for (const auto& [key, entry] : data.items())
        {
            if (keys.count(key) == 0) { stale.push_back(key); }
        }

        for (const std::string& key : stale) { data.erase(key); }
        return stale.size();
    }

    void asset_cache_t::remember_source(const std::string& out_path, const std::string& source_path)
    {
        if (data.contains(out_path) && data[out_path].is_object()) { data[out_path]["source"] = source_path; }
    }

    std::vector<std::string> asset_cache_t::sources_depending_on(const std::vector<std::filesystem::path>& files) const
    {
        auto canonical = [](const std::filesystem::path& path)
        {
            std::error_code ec;
            const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, ec);
            return (ec ? path : resolved).generic_string();
        };

        std::vector<std::string> wanted;
        for (const std::filesystem::path& file : files) { wanted.push_back(canonical(file)); }

        std::vector<std::string> found;
        for (const auto& [key, entry] : data.items())
        {
            if (!entry.is_object() || entry.value("non_output", false)) { continue; }

            const std::string source = entry.value("source", std::string{});
            if (source.empty() || !entry.contains("deps") || !entry["deps"].is_array()) { continue; }

            for (const nlohmann::json& dep : entry["deps"])
            {
                if (!dep.is_string()) { continue; }

                const std::string dep_path = canonical(dep.get<std::string>());
                if (std::find(wanted.begin(), wanted.end(), dep_path) != wanted.end())
                {
                    found.push_back(source);
                    break;
                }
            }
        }

        return found;
    }

    void asset_cache_t::forget(const std::string& out_path) { data.erase(out_path); }

    bool asset_cache_t::is_known_non_output(const std::string& source_path, const std::string& identity) const
    {
        const auto it = data.find(source_path);
        if (it == data.end() || !it->is_object()) { return false; }
        if (!it->value("non_output", false)) { return false; }

        std::vector<std::filesystem::path> deps;
        if (it->contains("deps") && (*it)["deps"].is_array())
        {
            for (const nlohmann::json& dep : (*it)["deps"]) { deps.emplace_back(dep.get<std::string>()); }
        }
        else
        {
            deps.emplace_back(source_path);
        }

        return it->value("hash", std::string{}) == combined_dep_hash(deps, identity, {});
    }

    void asset_cache_t::mark_non_output(const std::string& source_path, const std::vector<std::filesystem::path>& deps,
                                        const std::string& identity, const file_hashes_t* before)
    {
        update_cache(source_path, deps, identity, {}, {}, {}, before);
        data[source_path]["non_output"] = true;
    }
} // namespace tau::cooker