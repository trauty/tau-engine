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

    // what a game runs with, top-level keys of the .tauproject; a standalone build reads them from the cooked tree
    // (project::RUNTIME_FILE)
    struct project_settings_t
    {
        static constexpr u32 FIXED_UPDATE_HZ_MIN = 10;
        static constexpr u32 FIXED_UPDATE_HZ_MAX = 1000;

        // a scene under game://assets/ by path or guid
        std::string startup_scene;
        // fixed steps per game second (physics, the FIXED stage); a change applies at the next Play
        u32 fixed_update_hz = 60;
        // a graphics preset table under game://assets/ by path or guid, empty: the engine's
        std::string graphics_presets;
        // an audio mixer (audio_mixer_t) under game://assets/ by path or guid, empty: only the master bus
        std::string audio_mixer;
    };

    struct project_t
    {
        // also the game library's and the standalone binary's name (tau.game sets it)
        std::string project_name;

        i32 project_version = 0;

        // major.minor
        std::string engine_version;

        project_settings_t settings;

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
        // the runtime part alone (name, settings, physics layers), as write_runtime wrote it; no paths
        TAU_ENGINE_API static bool load_runtime(const std::filesystem::path& file, project_t& out);
        // the cooker, into the cooked game tree
        TAU_ENGINE_API static bool write_runtime(const std::filesystem::path& file, const project_t& project);
        // rewrites the file as the current schema, keeping its other fields and their order
        TAU_ENGINE_API static bool set_engine_version(const std::filesystem::path& project_file,
                                                      const std::string& version);

        TAU_ENGINE_API static bool set_import_defaults(const std::filesystem::path& project_file,
                                                       const nlohmann::json& defaults);
        TAU_ENGINE_API static bool set_physics_layers(const std::filesystem::path& project_file,
                                                      const physics::layers_t& layers);
        TAU_ENGINE_API static bool set_settings(const std::filesystem::path& project_file,
                                                const project_settings_t& settings);
    };

    namespace project
    {
        // in the cooked game tree, beside its guid map
        inline constexpr std::string_view RUNTIME_FILE = "project.json";
        // beside the cooked game tree: the saves and options of runs from the project file, apart from the shipped
        // game's
        inline constexpr std::string_view USER_FOLDER = "user";

        // the physics layers, the preset table and the audio mixer now, the fixed update rate from the next Play
        TAU_ENGINE_API void apply(const project_t& project);
        // what apply last took; the defaults without a project
        TAU_ENGINE_API const project_settings_t& settings();
        // game:// on the project's cooked tree and its guid map, user:// on USER_FOLDER, then apply; engine:// stays on
        // the engine's own tree
        TAU_ENGINE_API void mount(const project_t& project);
        // an asset by guid or path under game://assets/ (a scene, the preset table, the mixer) -> vfs path
        TAU_ENGINE_API std::string asset_path(std::string_view ref);
    } // namespace project

    // "0.1.3" -> "0.1"
    TAU_ENGINE_API std::string major_minor(std::string_view version);
    // compares major.minor only, <0 when a is older
    TAU_ENGINE_API i32 compare_major_minor(std::string_view a, std::string_view b);
} // namespace tau
