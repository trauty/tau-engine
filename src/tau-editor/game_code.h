#pragma once

#include <filesystem>
#include <future>
#include <memory>

namespace tau
{
    struct editor_context_t;
    struct project_t;
} // namespace tau

namespace tau::os { class process_cancel_t; }

// the project's game library: built with xmake, loaded from a copy, hot reloaded when its build trigger moves
namespace tau::editor::game_code
{
    void init(editor_context_t& ctx);

    // one build with its own cancel token: cancelling it never stops a newer one
    struct build_t
    {
        std::shared_future<bool> done;
        std::shared_ptr<os::process_cancel_t> cancel;
    };

    // configure and build off the UI thread, one build at a time: a running one is cancelled and waited for first
    build_t start_build(const std::filesystem::path& project_file);
    bool build_finished(const build_t& build);
    void cancel_build(const build_t& build);
    bool build_cancelled(const build_t& build);
    // cancels the running build and waits for it, before the engine shuts down
    void shutdown();

    bool load(const project_t& project, editor_context_t& ctx);
    void unload(editor_context_t& ctx);

    void update(editor_context_t& ctx);
} // namespace tau::editor::game_code
