#include "tau/project.h"

#include "tau/asset.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/vfs.h"

#include "json/json.hpp"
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
                    layers.names[slot] = name.get<std::string>();
                }
            }
            if (layers.names[0].empty()) { layers.names[0] = "Default"; }

            const auto slot_of = [&](const nlohmann::json& name) -> u32
            {
                if (!name.is_string()) { return physics::MAX_LAYERS; }
                for (u32 slot = 0; slot < physics::MAX_LAYERS; slot++)
                {
                    if (!layers.names[slot].empty() && layers.names[slot] == name.get<std::string>()) { return slot; }
                }
                return physics::MAX_LAYERS;
            };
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
                    layers.collides[a] &= ~(1u << b);
                    layers.collides[b] &= ~(1u << a);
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
                    if (!layers.names[b].empty() && ((layers.collides[a] >> b) & 1u) == 0)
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
    } // namespace

    bool project_t::load(const std::filesystem::path& project_file, project_t& out)
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(project_file, ec))
        {
            TAU_LOG_ERROR("PROJECT", "Not a project file: {}", project_file.string());
            return false;
        }

        std::ifstream file(project_file);
        if (!file.is_open())
        {
            TAU_LOG_ERROR("PROJECT", "Could not open project file: {}", project_file.string());
            return false;
        }

        nlohmann::json data = nlohmann::json::parse(file, nullptr, false);
        if (data.is_discarded())
        {
            TAU_LOG_ERROR("PROJECT", "Project file is not valid: {}", project_file.string());
            return false;
        }

        project_t p;
        p.project_name = data.value("project_name", "tau-game");
        p.startup_scene = data.value("startup_scene", "");
        if (const auto it = data.find("import_defaults"); it != data.end() && it->is_object())
        {
            p.import_defaults = *it;
        }
        if (const auto it = data.find("physics"); it != data.end() && it->is_object())
        {
            p.physics_layers = layers_from_json(*it, project_file);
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

    namespace project
    {
        void mount(const project_t& project)
        {
            physics::set_project_layers(project.physics_layers);

            const std::filesystem::path game = project.cooked_assets_dir / vfs::GAME_NS;
            vfs::mount(vfs::asset_prefix(vfs::GAME_NS), game.generic_string() + "/");

            // stale game:// entries from another project
            for (const auto& [path, guid] : assets::locations(vfs::asset_prefix(vfs::GAME_NS)))
            {
                assets::remove_location(path);
            }
            assets::read_guid_map((game / assets::GUID_MAP_FILE).generic_string());
        }

        std::string scene_path(std::string_view ref)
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
