#pragma once
#include "defines.h"

#include <fmt/format.h>
#include <stddef.h>
#include <string>
#include <string_view>
#include <vector>

#ifdef ERROR
    #undef ERROR
#endif

namespace tau::log
{
    enum class level_e : u8_t
    {
        LOG_TRACE,
        LOG_DEBUG,
        LOG_INFO,
        LOG_WARN,
        LOG_ERROR,
        LOG_FATAL
    };

    struct entry_t
    {
        level_e level;
        std::string category;
        std::string message;
    };

    TAU_ENGINE_API void set_level(level_e level);
    TAU_ENGINE_API bool enabled(level_e level);
    // trace, debug, info, warn, error, fatal; false for anything else
    TAU_ENGINE_API bool parse_level(std::string_view name, level_e& out);
    TAU_ENGINE_API void set_max_file_size(size_t size);

    // a path with an extension names the file, anything else is a directory for a dated file
    // rotates by size once max_file_size is passed
    TAU_ENGINE_API bool to_file(const std::string& path);

    // keeps the most recent lines in memory for a UI. off by default
    // the editor enables it before anything else logs, so its console has the whole session
    TAU_ENGINE_API void set_history_capacity(size_t max_lines);

    // appends everything logged since `cursor` and moves it forward
    // a cursor older than the oldest held line resumes from that line
    TAU_ENGINE_API void read_history(u64_t& cursor, std::vector<entry_t>& out);

    // strips escape sequences from child output (the cooker, xmake) before it is logged, and a trailing carriage return
    TAU_ENGINE_API std::string strip_ansi(std::string_view text);

    TAU_ENGINE_API void init();
    TAU_ENGINE_API void shutdown();
    // FATAL returns once every line queued before it is written and flushed (callers abort next)
    TAU_ENGINE_API void write(level_e level, const char* category, std::string_view msg);
} // namespace tau::log

#ifndef TAU_LOG_LEVEL
    #define TAU_LOG_LEVEL tau::log::level_e::LOG_DEBUG
#endif

// do-while: safe under an unbraced if / else. the runtime level is checked before the message is formatted
#define TAU_LOG_AT(lvl, cat, fmtstr, ...)                                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        if constexpr (lvl >= TAU_LOG_LEVEL)                                                                            \
        {                                                                                                              \
            if (tau::log::enabled(lvl)) { tau::log::write(lvl, cat, fmt::format(fmtstr __VA_OPT__(, ) __VA_ARGS__)); } \
        }                                                                                                              \
    } while (0)

#define TAU_LOG_TRACE(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_TRACE, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
#define TAU_LOG_DEBUG(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_DEBUG, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
#define TAU_LOG_INFO(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_INFO, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
#define TAU_LOG_WARN(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_WARN, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
#define TAU_LOG_ERROR(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_ERROR, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
#define TAU_LOG_FATAL(cat, fmtstr, ...) TAU_LOG_AT(tau::log::level_e::LOG_FATAL, cat, fmtstr __VA_OPT__(, ) __VA_ARGS__)
