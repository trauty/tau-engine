#pragma once

#include "slang-tag-version.h"
#include "tau/assets/animation_format.h"
#include "tau/assets/material_format.h"
#include "tau/assets/mesh_format.h"
#include "tau/assets/scene_format.h"
#include "tau/assets/shader_format.h"
#include "tau/defines.h"

#include "json/json.hpp"
#include <filesystem>
#include <fstream>
#include <meshoptimizer.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace tau::cooker
{
    inline constexpr int COOKER_VERSION = 10;

    // debug cooks keep debug info and skip optimisation, for RenderDoc
    // part of the cook identity along with the Slang version
#ifdef TAU_COOK_SHADER_DEBUG
    inline constexpr bool COOK_SHADER_DEBUG = true;
#else
    inline constexpr bool COOK_SHADER_DEBUG = false;
#endif

    // gpu_structs.h sizes in the shader key: a size change recooks shaders
    inline u64_t g_layout_stamp = 0;

    inline void set_layout_stamp(u64_t stamp) { g_layout_stamp = stamp; }

    inline u64_t hash_file(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) { return 0; }

        XXH3_state_t* state = XXH3_createState();
        if (!state) { return 0; }

        XXH3_64bits_reset(state);

        constexpr size_t BUFFER_SIZE = 64 * 1024;
        char buffer[BUFFER_SIZE];

        while (file.read(buffer, sizeof(buffer)) || file.gcount() > 0)
        {
            XXH3_64bits_update(state, buffer, file.gcount());
        }

        u64_t final_hash = XXH3_64bits_digest(state);
        XXH3_freeState(state);

        return final_hash;
    }

    // a cook's inputs by content hash, as needs_cooking read them before it
    using file_hashes_t = std::unordered_map<std::string, u64_t>;

    // a run's dir: paths under it are saved as "{token}/rest", so a cache survives its project or engine moving
    struct cache_root_t
    {
        std::string token;
        std::string dir;
    };

    struct asset_cache_t
    {
        // absolute paths in memory, root relative on disk
        nlohmann::json data = nlohmann::json::object();
        std::string path;

        asset_cache_t(const std::string& path, std::vector<cache_root_t> roots);

        void load();
        bool save();

        // uses the deps the previous cook recorded, else `deps`
        // a cook that finds more than predicted passes the real list to update_cache
        // identity: what the type's output depends on besides its files and settings (cooker_t::identity)
        // before: the inputs' hashes, for update_cache / mark_non_output after the cook
        bool needs_cooking(const std::string& out_path, const std::vector<std::filesystem::path>& deps,
                           const std::string& identity, const std::string& settings = {},
                           file_hashes_t* before = nullptr);
        void forget(const std::string& out_path);

        // a source that cooked to nothing on purpose, e.g. an import only .slang
        // recorded so it is not recompiled every run
        bool is_known_non_output(const std::string& source_path, const std::string& identity) const;
        // before: an input whose content differs from it now was edited during the cook, so the entry is left
        // stale and the next run cooks it again
        void mark_non_output(const std::string& source_path, const std::vector<std::filesystem::path>& deps,
                             const std::string& identity, const file_hashes_t* before = nullptr);
        void update_cache(const std::string& out_path, const std::vector<std::filesystem::path>& deps,
                          const std::string& identity, const std::string& source_path = {},
                          const std::string& settings = {}, const std::vector<std::filesystem::path>& outputs = {},
                          const file_hashes_t* before = nullptr);
        // files the cook of out_path wrote besides it
        std::vector<std::string> outputs_of(const std::string& out_path) const;

        // sources whose last cook read any of `files`, via the reverse of the recorded deps
        // outputs cooked before sources were recorded are missed until the next full cook
        std::vector<std::string> sources_depending_on(const std::vector<std::filesystem::path>& files) const;
        void remember_source(const std::string& out_path, const std::string& source_path);

        // a source moved with its guid (editor, or outside with its .meta): its entry's deps follow it, so
        // needs_cooking compares contents instead of recooking; nothing when the old source still exists
        void follow_source(const std::string& out_path, const std::string& source_path);

        // drops entries not in `keys` and returns the count. only a full cook knows the live keys
        size_t retain_only(const std::unordered_set<std::string>& keys);

      private:
        // longest dir first
        std::vector<cache_root_t> roots;

        std::string relative(const std::string& absolute) const;
        std::string absolute(const std::string& relative) const;
        // keys and every path in the entries, through `fn`
        nlohmann::json mapped(const nlohmann::json& from,
                              std::string (asset_cache_t::*fn)(const std::string&) const) const;

        // read: each dep's hash; changed: set when a dep's hash differs from before's
        static std::string combined_dep_hash(const std::vector<std::filesystem::path>& deps,
                                             const std::string& identity, const std::string& settings,
                                             file_hashes_t* read = nullptr, const file_hashes_t* before = nullptr,
                                             bool* changed = nullptr);
    };
} // namespace tau::cooker