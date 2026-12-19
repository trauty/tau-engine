#pragma once

#include "tau/defines.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace tau_toolchain::unpack
{
    enum class format_e : u8
    {
        TAR_ZSTD,
        TAR_XZ,
        TAR_GZ,
        ZIP,
        UNKNOWN,
    };

    format_e format_of(const std::string& type);

    // keep: globs over the archive's paths after strip ("*" within a folder, "**" across), "from=>to" renames one file
    struct plan_t
    {
        std::filesystem::path to;
        int strip = 0;
        std::vector<std::string> keep;
        // tar formats: the compressed bytes read so far, once per entry
        std::function<void(u64 done, u64 total)> progress;
    };

    struct stats_t
    {
        u32 files = 0;
        u64 bytes = 0;
    };

    // streams the archive once, writes only the kept files; error empty on success
    stats_t unpack_archive(const std::filesystem::path& archive, format_e format, const plan_t& plan,
                           std::string& error);

    std::string sha256_file(const std::filesystem::path& file);

    bool glob_match(std::string_view pattern, std::string_view path);
    // files and folders below root whose relative path matches
    std::vector<std::filesystem::path> glob(const std::filesystem::path& root, const std::string& pattern);
} // namespace tau_toolchain::unpack
