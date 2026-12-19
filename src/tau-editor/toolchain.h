#pragma once

#include <string>

// the engine folder's own toolchain (tau-toolchain beside the binaries): whether this engine builds games with it, and
// the one-time fetch behind the editor's prompt
namespace tau::editor::toolchain
{
    enum class state_e
    {
        // the engine records the system's toolchain: nothing to fetch
        NOT_USED,
        READY,
        MISSING,
        // the manifest changed since the fetch
        OUTDATED,
    };

    // runs tau-toolchain status, a process: the build thread asks
    state_e query();
    // the prompt for the last query: what downloads, about how much, Microsoft's license on Windows
    std::string question();
    // Microsoft's license on Windows, nullptr where nothing needs accepting
    const char* license_url();

    // the license accepted by the prompt's button
    void start_fetch();
    bool fetching();
    // once fetching() is false
    bool fetch_succeeded();
    void cancel_fetch();
    bool fetch_cancelled();
    // the fetch's last output line
    std::string progress();
    // cancels a running fetch and waits for it
    void shutdown();
} // namespace tau::editor::toolchain
