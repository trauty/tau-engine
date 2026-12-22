#pragma once

#include "tau/defines.h"

#include <SDL3/SDL_iostream.h>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tau::vfs
{
    // host://: what the running program keeps (pipeline cache, logs, captures), a folder named game_name in the user's
    // home unless one is mounted already. user://: the game's saves and options, the same folder in a shipped game; a
    // project file puts it into the project's (project::mount)
    TAU_ENGINE_API void init(std::string_view game_name);
    TAU_ENGINE_API void shutdown();

    // longest alias wins; a file path can be an alias
    TAU_ENGINE_API void mount(const std::string& alias, const std::string& physical_path);
    TAU_ENGINE_API void unmount(const std::string& alias);

    // beside the binary: parent of the engine/ and game/ trees (each holds its guid map); empty if none
    TAU_ENGINE_API const std::string& cooked_root();

    // "game://assets/x.png" -> {"game://", "assets/x.png"}; no protocol: {"", path}
    struct path_parts_t
    {
        std::string_view protocol;
        std::string_view rest;
    };

    TAU_ENGINE_API path_parts_t split_protocol(std::string_view virtual_path);

    // asset paths: "<ns>://assets/<rel>"
    inline constexpr std::string_view GAME_NS = "game";
    inline constexpr std::string_view ENGINE_NS = "engine";

    struct asset_path_parts_t
    {
        std::string_view ns;
        std::string_view rel;
    };

    TAU_ENGINE_API std::optional<asset_path_parts_t> split_asset_path(std::string_view virtual_path);
    TAU_ENGINE_API std::string asset_path(std::string_view ns, std::string_view rel);
    // "<ns>://assets/"
    TAU_ENGINE_API std::string asset_prefix(std::string_view ns);

    TAU_ENGINE_API std::string resolve(std::string_view virtual_path);

    TAU_ENGINE_API bool exists(const std::string& virtual_path);

    // nullopt: missing or unreadable
    TAU_ENGINE_API std::optional<std::vector<u8>> read_bytes(const std::string& virtual_path);
    // 0 when missing
    TAU_ENGINE_API u64 file_size(const std::string& virtual_path);
    TAU_ENGINE_API std::string read_text(const std::string& virtual_path);

    TAU_ENGINE_API SDL_IOStream* open_read(const std::string& virtual_path);
} // namespace tau::vfs