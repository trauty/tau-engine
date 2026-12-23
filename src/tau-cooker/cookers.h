#pragma once

#include "tau/defines.h"
#include "tau/os.h"

#include "json/json.hpp"
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tau::cooker
{
    struct cook_env_t
    {
        std::string name_space;
        std::vector<std::string> input_dirs;
        std::vector<std::string> include_dirs;
        // the project's import_defaults, empty for the engine's own assets
        nlohmann::json import_defaults = nlohmann::json::object();
        // cores one cook may use, 0: all (a parallel batch gives each one)
        u32 threads = 0;
        // the generated class module's folder, a search path of every shader cook
        std::string generated_dir;
        // [MaterialClass] files the scan found (canonical source -> struct, IShadedClass), checked against each cook
        struct scanned_class_t
        {
            std::string name;
            bool shaded = false;
        };
        std::unordered_map<std::string, scanned_class_t> class_names;
        // the class structs in id order: what generic entries are specialised for
        std::vector<std::string> class_order;
        // particle effects edited in the editor and not saved, by source: their graphs are read from here
        std::unordered_map<std::string, nlohmann::json> unsaved;
    };

    struct cook_result_t
    {
        bool ok = false;
        bool produced_output = true;
        std::vector<std::filesystem::path> deps;
        // files written beside `out` (a models sub assets)
        std::vector<std::filesystem::path> outputs;
    };

    using cook_fn_t = cook_result_t (*)(const cook_env_t& env, const std::string& in, const std::string& out);

    using prepare_fn_t = nlohmann::json (*)(const cook_env_t& env, const std::string& in);

    // a source with sub assets: their names and guids, before any cook so references resolve
    using list_fn_t = std::vector<std::pair<std::string, u64>> (*)(const cook_env_t& env, const std::string& in);

    // settings of other types a cook reads, for the cache key
    using other_settings_fn_t = std::string (*)(const cook_env_t& env);

    // what a type's output depends on besides its files and settings (format versions, libraries), for the cache key
    using identity_fn_t = std::string (*)();

    using working_set_fn_t = u64 (*)(const cook_env_t& env, const std::string& in);

    struct cooker_t
    {
        cook_fn_t cook = nullptr;
        prepare_fn_t prepare = nullptr;
        list_fn_t list = nullptr;
        other_settings_fn_t other_settings = nullptr;
        identity_fn_t identity = nullptr;
        // cooks of this type read and write nothing another cook does: run side by side
        bool parallel = false;
        // estimated peak bytes of one cook, bounds how many run side by side
        working_set_fn_t working_set = nullptr;
    };

    cooker_t cooker_for(std::string_view type_key);

    // jobs side by side: one cook on this machine at a time, as each budgets most of the free memory
    // false: another one has the turn (wait = false only)
    bool take_turn(os::file_lock_t& turn, bool wait);
    // two thirds of what is free now
    u64 memory_budget();

    std::filesystem::path resolve_source(const cook_env_t& env, const std::string& vfs_path);
    // a file under an input dir to its vfs path, empty elsewhere
    std::string vfs_of(const cook_env_t& env, const std::filesystem::path& file);
} // namespace tau::cooker
