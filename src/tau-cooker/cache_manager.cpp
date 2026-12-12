#include "cache_manager.h"

#include "tau/asset_sources.h"
#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

namespace tau::cooker
{
    namespace
    {
        // where a move took a path, as roots: the two paths less their common tail (a/b/x -> c/b/x: a -> c)
        struct moved_t
        {
            std::string from;
            std::string to;

            std::string apply(const std::string& path) const
            {
                if (path == from) { return to; }
                if (path.size() > from.size() && path.starts_with(from) && path[from.size()] == '/')
                {
                    return to + path.substr(from.size());
                }
                return path;
            }
        };

        moved_t moved_roots(const std::filesystem::path& from, const std::filesystem::path& to)
        {
            const std::vector<std::filesystem::path> a(from.begin(), from.end());
            const std::vector<std::filesystem::path> b(to.begin(), to.end());
            size_t i = a.size();
            size_t j = b.size();
            while (i > 1 && j > 1 && a[i - 1] == b[j - 1])
            {
                i--;
                j--;
            }

            std::filesystem::path root_a;
            std::filesystem::path root_b;
            for (size_t k = 0; k < i; k++) { root_a /= a[k]; }
            for (size_t k = 0; k < j; k++) { root_b /= b[k]; }
            return {root_a.generic_string(), root_b.generic_string()};
        }

        // every later read takes the shape as given
        bool well_formed(const nlohmann::json& entry)
        {
            if (!entry.is_object()) { return false; }
            for (const char* key : {"hash", "source"})
            {
                const auto it = entry.find(key);
                if (it != entry.end() && !it->is_string()) { return false; }
            }
            for (const char* key : {"deps", "outputs"})
            {
                const auto it = entry.find(key);
                if (it == entry.end()) { continue; }
                if (!it->is_array()) { return false; }
                for (const nlohmann::json& item : *it)
                {
                    if (!item.is_string()) { return false; }
                }
            }
            const auto non_output = entry.find("non_output");
            return non_output == entry.end() || non_output->is_boolean();
        }
    } // namespace

    asset_cache_t::asset_cache_t(const std::string& path, std::vector<cache_root_t> roots)
        : path(path), roots(std::move(roots))
    {
        std::sort(this->roots.begin(), this->roots.end(),
                  [](const cache_root_t& a, const cache_root_t& b) { return a.dir.size() > b.dir.size(); });
    }

    std::string asset_cache_t::relative(const std::string& absolute) const
    {
        for (const cache_root_t& root : roots)
        {
            if (root.dir.empty() || !absolute.starts_with(root.dir)) { continue; }
            if (absolute.size() == root.dir.size()) { return "{" + root.token + "}"; }
            if (absolute[root.dir.size()] == '/') { return "{" + root.token + "}" + absolute.substr(root.dir.size()); }
        }
        return absolute;
    }

    std::string asset_cache_t::absolute(const std::string& relative) const
    {
        if (!relative.starts_with('{')) { return relative; }

        const size_t close = relative.find('}');
        if (close == std::string::npos) { return relative; }

        // a root this run does not have: the path stays unreadable, its entry cooks again
        const std::string_view token = std::string_view(relative).substr(1, close - 1);
        for (const cache_root_t& root : roots)
        {
            if (root.token == token) { return root.dir + relative.substr(close + 1); }
        }
        return relative;
    }

    nlohmann::json asset_cache_t::mapped(const nlohmann::json& from,
                                         std::string (asset_cache_t::*fn)(const std::string&) const) const
    {
        nlohmann::json out = nlohmann::json::object();
        for (const auto& [key, entry] : from.items())
        {
            nlohmann::json copy = entry;
            if (const auto source = copy.find("source"); source != copy.end() && source->is_string())
            {
                *source = (this->*fn)(source->get<std::string>());
            }
            for (const char* list : {"deps", "outputs"})
            {
                const auto it = copy.find(list);
                if (it == copy.end() || !it->is_array()) { continue; }
                for (nlohmann::json& item : *it)
                {
                    if (item.is_string()) { item = (this->*fn)(item.get<std::string>()); }
                }
            }
            out[(this->*fn)(key)] = std::move(copy);
        }
        return out;
    }

    void asset_cache_t::load()
    {
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) { return; }

        // a broken cache costs recooks, never the run
        std::ifstream in(path, std::ios::binary);
        nlohmann::json parsed = nlohmann::json::parse(in, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object())
        {
            TAU_LOG_WARN("ASSET_COOKER", "{} is unreadable, everything cooks again", path);
            return;
        }

        size_t dropped = 0;
        for (auto it = parsed.begin(); it != parsed.end();)
        {
            if (well_formed(*it)) { it++; }
            else
            {
                it = parsed.erase(it);
                dropped++;
            }
        }
        if (dropped > 0) { TAU_LOG_WARN("ASSET_COOKER", "Dropped {} malformed entries of {}", dropped, path); }
        data = mapped(parsed, &asset_cache_t::absolute);
    }

    bool asset_cache_t::save() { return os::write_file_atomic(path, mapped(data, &asset_cache_t::relative).dump(4)); }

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
            const u64 hash = hash_file(dep);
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

    std::unordered_map<std::string, u32> asset_cache_t::kernel_ms(const std::string& out_path) const
    {
        std::unordered_map<std::string, u32> out;
        const auto it = data.find(out_path);
        if (it == data.end() || !it->is_object()) { return out; }
        const auto ms = it->find("kernel_ms");
        if (ms == it->end() || !ms->is_object()) { return out; }
        for (const auto& [key, value] : ms->items())
        {
            if (value.is_number_unsigned()) { out[key] = value.get<u32>(); }
        }
        return out;
    }

    void asset_cache_t::set_kernel_ms(const std::string& out_path, const std::unordered_map<std::string, u32>& ms)
    {
        nlohmann::json object = nlohmann::json::object();
        for (const auto& [key, value] : ms) { object[key] = value; }
        data[out_path]["kernel_ms"] = std::move(object);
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

    void asset_cache_t::follow_source(const std::string& out_path, const std::string& source_path)
    {
        namespace fs = std::filesystem;
        const auto it = data.find(out_path);
        if (it == data.end() || !it->is_object()) { return; }

        const std::string old_source = it->value("source", std::string{});
        std::error_code ec;
        if (old_source.empty() || old_source == source_path || fs::exists(old_source, ec)) { return; }

        const moved_t sources = moved_roots(old_source, source_path);
        nlohmann::json deps = nlohmann::json::array();
        for (const nlohmann::json& dep : it->value("deps", nlohmann::json::array()))
        {
            if (!dep.is_string()) { continue; }

            // one still in place did not move with it, even under the moved folder's old name
            const std::string dep_path = dep.get<std::string>();
            if (dep_path == asset_sources::meta_path(old_source))
            {
                deps.push_back(asset_sources::meta_path(source_path));
            }
            else
            {
                deps.push_back(fs::exists(dep_path, ec) ? dep_path : sources.apply(dep_path));
            }
        }

        (*it)["deps"] = std::move(deps);
        (*it)["source"] = source_path;
        TAU_LOG_INFO("ASSET_COOKER", "{} moved to {}, its cook follows", old_source, source_path);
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