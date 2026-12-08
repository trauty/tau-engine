#pragma once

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

    // own cancel token: never stops a newer build
    struct build_t
    {
        std::shared_future<bool> done;
        std::shared_ptr<os::process_cancel_t> cancel;
    };

    // off the UI thread; cancels and waits a running one first
    build_t start_build(const std::filesystem::path& project_file);
    bool build_finished(const build_t& build);
    void cancel_build(const build_t& build);
    bool build_cancelled(const build_t& build);
    // before engine shutdown
    void shutdown();

    bool load(const project_t& project, editor_context_t& ctx);
    void unload(editor_context_t& ctx);

    void update(editor_context_t& ctx);
} // namespace tau::editor::game_code
