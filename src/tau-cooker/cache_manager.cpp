#include "cache_manager.h"

#include "tau/asset.h"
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
            std::size_t i = a.size();
            std::size_t j = b.size();
            while (i > 1 && j > 1 && a[i - 1] == b[j - 1])
            {
                i--;
                j--;
            }

            std::filesystem::path root_a;
            std::filesystem::path root_b;
            for (std::size_t k = 0; k < i; k++) { root_a /= a[k]; }
            for (std::size_t k = 0; k < j; k++) { root_b /= b[k]; }
            return {root_a.generic_string(), root_b.generic_string()};
        }

        // every later read takes the shape as given
        bool well_formed(const nlohmann::json& entry)
        {
            if (!entry.is_object()) { return false; }
            for (const char* key : {"hash", "source", "guid"})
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

        std::size_t dropped = 0;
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
        data = std::move(parsed);
    }

    bool asset_cache_t::save() { return os::write_file_atomic(path, data.dump(4)); }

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

    void asset_cache_t::index_guids()
    {
        if (by_guid_built) { return; }

        by_guid_built = true;
        for (const auto& [key, entry] : data.items())
        {
            const std::string text = entry.is_object() && !entry.value("non_output", false)
                                         ? entry.value("guid", std::string{})
                                         : std::string{};
            if (!text.empty()) { by_guid[text] = key; }
        }
    }

    void asset_cache_t::remember_source(const std::string& out_path, const std::string& source_path, u64_t guid)
    {
        if (!data.contains(out_path) || !data[out_path].is_object()) { return; }

        data[out_path]["source"] = source_path;
        if (guid == 0) { return; }

        const std::string text = assets::guid_text(guid);
        data[out_path]["guid"] = text;

        // one entry per guid: an older one whose source moved away was cooked by a run the move raced
        index_guids();
        std::string& known = by_guid[text];
        if (!known.empty() && known != out_path && data.contains(known))
        {
            std::error_code ec;
            const std::string old_source = data[known].is_object() ? data[known].value("source", std::string{}) : "";
            if (!old_source.empty() && old_source != source_path && !std::filesystem::exists(old_source, ec))
            {
                data.erase(known);
            }
        }
        known = out_path;
    }

    bool asset_cache_t::adopt_moved(const std::string& out_path, const std::string& source_path, u64_t guid)
    {
        namespace fs = std::filesystem;
        if (guid == 0 || data.contains(out_path)) { return false; }

        index_guids();

        const std::string guid_text = assets::guid_text(guid);
        const auto found = by_guid.find(guid_text);
        if (found == by_guid.end() || !data.contains(found->second)) { return false; }
        const std::string old_key = found->second;

        nlohmann::json entry = data[old_key];
        const std::string old_source = entry.value("source", std::string{});
        std::error_code ec;
        if (old_source.empty() || old_source == source_path || fs::exists(old_source, ec)) { return false; }

        const moved_t sources = moved_roots(old_source, source_path);
        const moved_t outs = moved_roots(old_key, out_path);
        // a model's parts sit in a folder named like its source, beside its output
        const moved_t parts = {(fs::path(old_key).parent_path() / fs::path(old_source).filename()).generic_string(),
                               (fs::path(out_path).parent_path() / fs::path(source_path).filename()).generic_string()};

        nlohmann::json deps = nlohmann::json::array();
        for (const nlohmann::json& dep : entry.value("deps", nlohmann::json::array()))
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

        std::vector<std::pair<std::string, std::string>> outputs;
        for (const std::string& output : outputs_of(old_key))
        {
            const std::string moved = parts.apply(output);
            outputs.emplace_back(output, moved != output ? moved : outs.apply(output));
        }

        // the editor moved the cooked files with the source; outside it they are still at the old place
        const bool cooked_moved = fs::exists(out_path, ec);
        if (!cooked_moved && !fs::exists(old_key, ec)) { return false; }
        for (const auto& [from, to] : outputs)
        {
            if (!fs::exists(cooked_moved ? to : from, ec)) { return false; }
        }

        if (!cooked_moved)
        {
            std::vector<std::pair<std::string, std::string>> files = outputs;
            files.emplace_back(old_key, out_path);
            for (const auto& [from, to] : files)
            {
                fs::create_directories(fs::path(to).parent_path(), ec);
                fs::rename(from, to, ec);
                if (ec)
                {
                    TAU_LOG_WARN("ASSET_COOKER", "Could not move {} to {}: {}", from, to, ec.message());
                    return false;
                }
            }
        }

        nlohmann::json moved_outputs = nlohmann::json::array();
        for (const auto& [from, to] : outputs) { moved_outputs.push_back(to); }
        if (!moved_outputs.empty()) { entry["outputs"] = std::move(moved_outputs); }
        entry["deps"] = std::move(deps);
        entry["source"] = source_path;

        data.erase(old_key);
        data[out_path] = std::move(entry);
        by_guid[guid_text] = out_path;
        TAU_LOG_INFO("ASSET_COOKER", "{} moved to {}, its cook moves along", old_source, source_path);
        return true;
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