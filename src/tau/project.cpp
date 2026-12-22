#include "tau/project.h"

#include "tau/asset.h"
#include "tau/audio/audio_internal.h"
#include "tau/components/reflect.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/reflection.h"
#include "tau/render/settings.h"
#include "tau/vfs.h"

#include "json/json.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <utility>

namespace
{
#if TAU_PLATFORM_WIN
    constexpr const char* LIB_PREFIX = "";
    constexpr const char* LIB_EXT = ".dll";
#elif TAU_PLATFORM_LINUX
    constexpr const char* LIB_PREFIX = "lib";
    constexpr const char* LIB_EXT = ".so";
#endif
} // namespace

namespace tau
{
    namespace
    {
        // {"layers": {"<slot>": "<name>"}, "no_collision": [["<name>", "<name>"]]}; unnamed slots collide with all
        physics::layers_t layers_from_json(const nlohmann::json& data, const std::filesystem::path& file)
        {
            physics::layers_t layers;
            if (const auto it = data.find("layers"); it != data.end() && it->is_object())
            {
                for (const auto& [key, name] : it->items())
                {
                    char* end = nullptr;
                    const unsigned long slot = std::strtoul(key.c_str(), &end, 10);
                    if (key.empty() || *end != '\0' || slot >= physics::MAX_LAYERS || !name.is_string())
                    {
                        TAU_LOG_WARN("PROJECT", "{}: physics layer '{}' is not a slot 0-{} with a name", file.string(),
                                     key, physics::MAX_LAYERS - 1);
                        continue;
                    }
                    // empty: unnamed, slot 0 keeps "Default"
                    if (!name.get<std::string>().empty()) { layers.names[slot] = name.get<std::string>(); }
                }
            }

            const auto slot_of = [&](const nlohmann::json& name)
            { return name.is_string() ? layers.find(name.get<std::string>()) : physics::MAX_LAYERS; };
            if (const auto it = data.find("no_collision"); it != data.end() && it->is_array())
            {
                for (const nlohmann::json& pair : *it)
                {
                    const u32 a = pair.is_array() && pair.size() == 2 ? slot_of(pair[0]) : physics::MAX_LAYERS;
                    const u32 b = pair.is_array() && pair.size() == 2 ? slot_of(pair[1]) : physics::MAX_LAYERS;
                    if (a >= physics::MAX_LAYERS || b >= physics::MAX_LAYERS)
                    {
                        TAU_LOG_WARN("PROJECT", "{}: no_collision {} does not name two layers", file.string(),
                                     pair.dump());
                        continue;
                    }
                    layers.set_collide(a, b, false);
                }
            }
            return layers;
        }

        nlohmann::ordered_json layers_to_json(const physics::layers_t& layers)
        {
            nlohmann::ordered_json names = nlohmann::ordered_json::object();
            nlohmann::ordered_json pairs = nlohmann::ordered_json::array();
            for (u32 a = 0; a < physics::MAX_LAYERS; a++)
            {
                if (layers.names[a].empty()) { continue; }
                names[std::to_string(a)] = layers.names[a];
                for (u32 b = a; b < physics::MAX_LAYERS; b++)
                {
                    if (!layers.names[b].empty() && !layers.collide(a, b))
                    {
                        pairs.push_back({layers.names[a], layers.names[b]});
                    }
                }
            }
            nlohmann::ordered_json out = {
                {"layers", names}
            };
            if (!pairs.empty()) { out["no_collision"] = pairs; }
            return out;
        }

        // before engine::init (the runtimes read the project first): by key, not through reflection
        project_settings_t settings_from_json(const nlohmann::json& data, const std::filesystem::path& file)
        {
            project_settings_t s;
            s.startup_scene = data.value("startup_scene", "");
            s.graphics_presets = data.value("graphics_presets", "");
            s.audio_mixer = data.value("audio_mixer", "");
            if (const auto it = data.find("fixed_update_hz"); it != data.end())
            {
                if (it->is_number_unsigned()) { s.fixed_update_hz = it->get<u32>(); }
                else
                {
                    TAU_LOG_WARN("PROJECT", "{}: fixed_update_hz {} is not a whole number, using {}", file.string(),
                                 it->dump(), s.fixed_update_hz);
                }
            }
            const u32 hz = std::clamp(s.fixed_update_hz, project_settings_t::FIXED_UPDATE_HZ_MIN,
                                      project_settings_t::FIXED_UPDATE_HZ_MAX);
            if (hz != s.fixed_update_hz)
            {
                TAU_LOG_WARN("PROJECT", "{}: fixed_update_hz {} -> {}", file.string(), s.fixed_update_hz, hz);
                s.fixed_update_hz = hz;
            }
            return s;
        }

        // an ordered rewrite keeps the keys the file has where they are
        void settings_to_json(const project_settings_t& s, nlohmann::ordered_json& data)
        {
            data["startup_scene"] = s.startup_scene;
            data["fixed_update_hz"] = s.fixed_update_hz;
            data["graphics_presets"] = s.graphics_presets;
            data["audio_mixer"] = s.audio_mixer;
        }

        // what a game runs with, the same keys in both files
        void read_runtime(const nlohmann::json& data, const std::filesystem::path& file, project_t& p)
        {
            p.project_name = data.value("project_name", "tau-game");
            p.settings = settings_from_json(data, file);
            if (const auto it = data.find("physics"); it != data.end() && it->is_object())
            {
                p.physics_layers = layers_from_json(*it, file);
            }
        }

        bool read_json(const std::filesystem::path& file_path, nlohmann::json& out)
        {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(file_path, ec))
            {
                TAU_LOG_ERROR("PROJECT", "Not a project file: {}", file_path.string());
                return false;
            }

            std::ifstream file(file_path);
            if (!file.is_open())
            {
                TAU_LOG_ERROR("PROJECT", "Could not open project file: {}", file_path.string());
                return false;
            }

            out = nlohmann::json::parse(file, nullptr, false);
            if (out.is_discarded() || !out.is_object())
            {
                TAU_LOG_ERROR("PROJECT", "Project file is not valid: {}", file_path.string());
                return false;
            }
            return true;
        }

        project_settings_t g_applied;
    } // namespace

    bool project_t::load(const std::filesystem::path& project_file, project_t& out)
    {
        nlohmann::json data;
        if (!read_json(project_file, data)) { return false; }

        project_t p;
        read_runtime(data, project_file, p);
        if (const auto it = data.find("import_defaults"); it != data.end() && it->is_object())
        {
            p.import_defaults = *it;
        }

        if (data.contains("tauproject_version"))
        {
            const nlohmann::json& v = data["tauproject_version"];
            if (v.is_string()) { p.project_version = std::atoi(v.get<std::string>().c_str()); }
            else if (v.is_number()) { p.project_version = v.get<i32>(); }
        }
        if (p.project_version > TAU_PROJECT_VERSION)
        {
            TAU_LOG_WARN("PROJECT", "Project '{}' is schema version {}, newer than this engine's {}",
                         project_file.string(), p.project_version, TAU_PROJECT_VERSION);
        }

        // schema 1 also had engine.path, never read
        if (data.contains("engine") && data["engine"].is_object())
        {
            p.engine_version = major_minor(data["engine"].value("version", ""));
        }

        nlohmann::json paths = nlohmann::json::object();
        if (data.contains("paths") && data["paths"].is_object()) { paths = data["paths"]; }

        std::string bin_dir = paths.value("bin_dir", "bin");
        std::string assets_dir = paths.value("assets_dir", "assets");
        std::string cooked_assets_dir = paths.value("cooked_assets_dir", ".tau");

        p.project_dir = std::filesystem::absolute(project_file).parent_path();
        p.bin_dir = p.project_dir / bin_dir;
        p.assets_dir = p.project_dir / assets_dir;
        p.cooked_assets_dir = p.project_dir / cooked_assets_dir;

        std::string lib_file = std::string(LIB_PREFIX) + p.project_name + LIB_EXT;
        p.lib_path = p.bin_dir / lib_file;
        p.trigger_path = p.lib_path.string() + ".trigger";

        out = std::move(p);
        return true;
    }

    bool project_t::load_runtime(const std::filesystem::path& file, project_t& out)
    {
        nlohmann::json data;
        if (!read_json(file, data)) { return false; }

        project_t p;
        read_runtime(data, file, p);
        out = std::move(p);
        return true;
    }

    bool project_t::write_runtime(const std::filesystem::path& file, const project_t& project)
    {
        nlohmann::ordered_json data = {
            {"project_name", project.project_name}
        };
        settings_to_json(project.settings, data);
        data["physics"] = layers_to_json(project.physics_layers);
        const std::string text = data.dump(4) + "\n";

        // every cook writes it: an unchanged file keeps its time
        if (const std::optional<std::string> existing = os::read_file(file); existing && *existing == text)
        {
            return true;
        }
        return os::write_file_atomic(file, text);
    }

    namespace
    {
        bool rewrite_project(const std::filesystem::path& project_file,
                             const std::function<void(nlohmann::ordered_json&)>& edit)
        {
            nlohmann::ordered_json data;
            {
                std::ifstream file(project_file);
                data = nlohmann::ordered_json::parse(file, nullptr, false);
            }
            if (data.is_discarded() || !data.is_object())
            {
                TAU_LOG_ERROR("PROJECT", "Project file is not valid: {}", project_file.string());
                return false;
            }

            edit(data);

            return os::write_file_atomic(project_file, data.dump(4) + "\n");
        }
    } // namespace

    bool project_t::set_engine_version(const std::filesystem::path& project_file, const std::string& version)
    {
        return rewrite_project(project_file,
                               [&](nlohmann::ordered_json& data)
                               {
                                   data["tauproject_version"] = std::to_string(TAU_PROJECT_VERSION);
                                   // the library is named after project_name now
                                   data.erase("game_lib_name");
                                   data["engine"] = nlohmann::ordered_json{
                                       {"version", major_minor(version)}
                                   };
                               });
    }

    bool project_t::set_import_defaults(const std::filesystem::path& project_file, const nlohmann::json& defaults)
    {
        return rewrite_project(project_file,
                               [&](nlohmann::ordered_json& data)
                               {
                                   if (defaults.empty()) { data.erase("import_defaults"); }
                                   else
                                   {
                                       data["import_defaults"] = nlohmann::ordered_json::parse(defaults.dump());
                                   }
                               });
    }

    bool project_t::set_physics_layers(const std::filesystem::path& project_file, const physics::layers_t& layers)
    {
        return rewrite_project(project_file,
                               [&](nlohmann::ordered_json& data) { data["physics"] = layers_to_json(layers); });
    }

    bool project_t::set_settings(const std::filesystem::path& project_file, const project_settings_t& settings)
    {
        return rewrite_project(project_file, [&](nlohmann::ordered_json& data) { settings_to_json(settings, data); });
    }

    namespace project
    {
        void apply(const project_t& project)
        {
            physics::set_project_layers(project.physics_layers);
            g_applied = project.settings;
            renderer::settings::use_presets(asset_path(g_applied.graphics_presets));
            audio::detail::use_mixer(asset_path(g_applied.audio_mixer));
            const auto named =
                std::ranges::count_if(project.physics_layers.names, [](const std::string& n) { return !n.empty(); });
            TAU_LOG_INFO("PROJECT", "{}: fixed update {} Hz, {} physics layer(s), startup scene '{}'",
                         project.project_name, g_applied.fixed_update_hz, named, g_applied.startup_scene);
        }

        const project_settings_t& settings() { return g_applied; }

        void mount(const project_t& project)
        {
            const std::filesystem::path game = project.cooked_assets_dir / vfs::GAME_NS;
            vfs::mount(vfs::asset_prefix(vfs::GAME_NS), game.generic_string() + "/");
            vfs::mount("user://", (project.cooked_assets_dir / USER_FOLDER).generic_string() + "/");

            // stale game:// entries from another project
            for (const auto& [path, guid] : assets::locations(vfs::asset_prefix(vfs::GAME_NS)))
            {
                assets::remove_location(path);
            }
            assets::read_guid_map((game / assets::GUID_MAP_FILE).generic_string());

            // the preset table and the mixer load from the tree
            apply(project);
        }

        std::string asset_path(std::string_view ref)
        {
            if (ref.empty() || !vfs::split_protocol(ref).protocol.empty()) { return std::string(ref); }

            const asset_guid_t guid = assets::parse_guid(ref);
            const std::string by_guid = guid != 0 ? assets::path_of(asset_handle_t{guid}) : std::string{};
            return !by_guid.empty() ? by_guid : vfs::asset_path(vfs::GAME_NS, ref);
        }
    } // namespace project

    std::string major_minor(std::string_view version)
    {
        const size_t first = version.find('.');
        if (first == std::string_view::npos) { return std::string(version); }

        const size_t second = version.find('.', first + 1);
        return std::string(version.substr(0, second));
    }

    i32 compare_major_minor(std::string_view a, std::string_view b)
    {
        auto parts = [](std::string_view v)
        {
            const std::string mm = major_minor(v);
            const size_t dot = mm.find('.');
            const i32 major = std::atoi(mm.substr(0, dot).c_str());
            const i32 minor = dot == std::string::npos ? 0 : std::atoi(mm.substr(dot + 1).c_str());
            return std::pair{major, minor};
        };

        const auto [a_major, a_minor] = parts(a);
        const auto [b_major, b_minor] = parts(b);
        if (a_major != b_major) { return a_major < b_major ? -1 : 1; }
        if (a_minor != b_minor) { return a_minor < b_minor ? -1 : 1; }
        return 0;
    }
} // namespace tau

namespace tau::reflection
{
    void reflect_project(types_t& types)
    {
        structure<project_settings_t>(types, label("Project Settings"))
            .field<&project_settings_t::startup_scene>(
                tooltip("The scene a game starts with: a path under the project's assets or a guid"))
            .field<&project_settings_t::fixed_update_hz>(
                label("Fixed Update Rate"),
                range(project_settings_t::FIXED_UPDATE_HZ_MIN, project_settings_t::FIXED_UPDATE_HZ_MAX), logarithmic,
                units::HERTZ,
                tooltip("Fixed steps per game second: the physics and the FIXED stage. A change applies at the next "
                        "Play"))
            .field<&project_settings_t::graphics_presets>(
                tooltip("The graphics preset table (a data asset): a path under the project's assets or a guid. Its "
                        "rows may chain the engine's layers (engine://assets/settings/presets). Empty: the engine's "
                        "table"))
            .field<&project_settings_t::audio_mixer>(tooltip(
                "The buses the sounds go into (an Audio Mixer data asset): a path under the project's assets or "
                "a guid. Its inspector sets it too. Empty: only the master bus"));
    }
} // namespace tau::reflection
