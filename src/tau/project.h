#pragma once

#include "defines.h"
#include "physics/layers.h"

#include "json/json.hpp"
#include <filesystem>
#include <string>
#include <string_view>

namespace tau
{
    // 2: "engine" holds only the version the project is made for, no path
    constexpr i32 TAU_PROJECT_VERSION = 2;

    struct project_t
    {
        // also the game library's and the standalone binary's name (tau.game sets it)
        std::string project_name;

        i32 project_version = 0;

        std::string startup_scene;
        // major.minor
        std::string engine_version;

        std::filesystem::path project_dir;
        std::filesystem::path bin_dir;
        std::filesystem::path assets_dir;
        std::filesystem::path cooked_assets_dir;
        std::filesystem::path lib_path;
        std::filesystem::path trigger_path;

        nlohmann::json import_defaults = nlohmann::json::object();
        // "physics": the slots' names and the pairs that don't collide, by name
        physics::layers_t physics_layers;

        TAU_ENGINE_API static bool load(const std::filesystem::path& project_file, project_t& out);
        // rewrites the file as the current schema, keeping its other fields and their order
        TAU_ENGINE_API static bool set_engine_version(const std::filesystem::path& project_file,
                                                      const std::string& version);

        TAU_ENGINE_API static bool set_import_defaults(const std::filesystem::path& project_file,
                                                       const nlohmann::json& defaults);
        TAU_ENGINE_API static bool set_physics_layers(const std::filesystem::path& project_file,
                                                      const physics::layers_t& layers);
    };

    namespace project
    {
        // game:// on the project's cooked tree and its guid map, the project's physics layers; engine:// stays on the
        // engine's own tree
        TAU_ENGINE_API void mount(const project_t& project);
        // scene name (guid or path under game://assets/) -> vfs path
        TAU_ENGINE_API std::string scene_path(std::string_view ref);
    } // namespace project

    // "0.1.3" -> "0.1"
    TAU_ENGINE_API std::string major_minor(std::string_view version);
    // compares major.minor only, <0 when a is older
    TAU_ENGINE_API i32 compare_major_minor(std::string_view a, std::string_view b);
} // namespace tau
