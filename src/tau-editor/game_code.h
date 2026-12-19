#pragma once

#include "tau/game_library.h"

#include <filesystem>
#include <future>
#include <memory>

namespace tau
{
    struct editor_context_t;
    struct project_t;
} // namespace tau

namespace tau::os { struct process_cancel_t; }

// built with xmake, loaded from a copy, reloaded when the build trigger moves
namespace tau::editor::game_code
{
    void init();

    enum class build_result_e
    {
        OK,
        FAILED,
        // the engine builds games with its own toolchain, not downloaded yet (toolchain::query)
        NO_TOOLCHAIN,
    };

    // own cancel token: never stops a newer build
    struct build_t
    {
        std::shared_future<build_result_e> done;
        std::shared_ptr<os::process_cancel_t> cancel;
    };

    // off the UI thread; cancels and waits a running one first
    build_t start_build(const std::filesystem::path& project_file);
    bool build_finished(const build_t& build);
    void cancel_build(const build_t& build);
    bool build_cancelled(const build_t& build);
    // before engine shutdown
    void shutdown();

    // a loaded copy, so the next build can overwrite the original while this one runs
    struct library_t
    {
        game_library_t lib;
        std::filesystem::path copy;
        std::filesystem::path source;
        std::filesystem::path trigger;
        std::filesystem::file_time_type trigger_time;
    };

    // beside the running one, as a hot reload does: false changes nothing
    bool open_library(const project_t& project, library_t& out);
    // the running library and its world
    void unload(editor_context_t& ctx);
    // into the fresh world unload left
    void start(editor_context_t& ctx, const library_t& library);

    void update(editor_context_t& ctx);

    // the Recompile command's build, and its cancel
    bool building();
    bool cancelling();
    // the last Recompile failed, until the next starts
    bool build_failed();
    // a rebuilt library waiting for Edit to load
    bool reload_pending();
    // a Recompile stopped for the toolchain, true once: the open gate asks for its download
    bool take_toolchain_request();
} // namespace tau::editor::game_code
