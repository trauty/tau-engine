#include "toolchain.h"

#include "tau/log.h"
#include "tau/os.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>

namespace tau::editor::toolchain
{
    namespace
    {
        namespace fs = std::filesystem;

        std::mutex g_mutex;
        state_e g_state = state_e::NOT_USED;
        u64 g_download_mb = 0;
        std::string g_line;

        os::process_cancel_t g_cancel;
        std::shared_future<bool> g_fetch;

        fs::path tool_path()
        {
#if defined(_WIN32)
            return os::executable_dir() / "tau-toolchain.exe";
#else
            return os::executable_dir() / "tau-toolchain";
#endif
        }

        std::string size_text(u64 mb)
        {
            if (mb < 1024) { return std::to_string(mb) + " MB"; }
            const u64 tenths = (mb * 10 + 512) / 1024;
            return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
        }
    } // namespace

    state_e query()
    {
        state_e state = state_e::NOT_USED;
        u64 download_mb = 0;

        // toolchain.txt beside the binaries: the toolchain the engine was built with, games follow it
        const std::optional<std::string> recorded = os::read_file(os::executable_dir() / "toolchain.txt");
        if (recorded && recorded->rfind("tau", 0) == 0)
        {
            const os::process_result_t r = os::run_process(tool_path().string(), {"status"});
            state = r.exit_code == 0 ? state_e::READY : state_e::MISSING;

            // "<item> ok|missing|outdated <version>" per item, then "download <N> MB"
            bool missing = false;
            bool outdated = false;
            std::istringstream lines(r.output);
            for (std::string line; std::getline(lines, line);)
            {
                std::istringstream words(line);
                std::string first;
                std::string second;
                words >> first >> second;
                if (first == "download") { download_mb = std::strtoull(second.c_str(), nullptr, 10); }
                missing = missing || second == "missing";
                outdated = outdated || second == "outdated";
            }
            if (state == state_e::MISSING && outdated && !missing) { state = state_e::OUTDATED; }
        }

        std::lock_guard lock(g_mutex);
        g_state = state;
        g_download_mb = download_mb;
        return state;
    }

    std::string question()
    {
        std::lock_guard lock(g_mutex);
        const std::string size = g_download_mb ? ", about " + size_text(g_download_mb) : std::string();
#if defined(_WIN32)
        const char* parts = "xmake, LLVM, Microsoft's C++ library and Windows SDK, the VC++ runtime";
        const char* license =
            " Microsoft's C++ library and Windows SDK come under Microsoft's license: downloading them accepts it.";
#else
        const char* parts = "xmake, LLVM";
        const char* license = "";
#endif
        if (g_state == state_e::OUTDATED)
        {
            return "This engine's toolchain changed since it was downloaded: its changed parts download again into the "
                   "engine folder" +
                   size + "." + license + " Without them the game code is not rebuilt.";
        }
        return std::string("This engine builds game code with its own toolchain, kept in the engine folder (") + parts +
               "): a one-time download" + size + "." + license + " Without it the game code is not rebuilt.";
    }

    const char* license_url()
    {
#if defined(_WIN32)
        return "https://go.microsoft.com/fwlink/?LinkId=2086102";
#else
        return nullptr;
#endif
    }

    void start_fetch()
    {
        if (fetching()) { return; }
        g_cancel.reset();
        {
            std::lock_guard lock(g_mutex);
            g_line = "Starting the download ...";
        }

        g_fetch =
            std::async(
                std::launch::async,
                []
                {
                    auto forward = [](std::string_view raw)
                    {
                        std::string line = log::strip_ansi(raw);
                        const size_t start = line.find_first_not_of(' ');
                        if (start == std::string::npos) { return; }
                        line.erase(0, start);

                        // the tool's failures: "download failed", "sha-256 mismatch", "... failed"
                        if (line.find("failed") != std::string::npos || line.find("mismatch") != std::string::npos)
                        {
                            TAU_LOG_ERROR("TOOLCHAIN", "{}", line);
                        }
                        else
                        {
                            TAU_LOG_INFO("TOOLCHAIN", "{}", line);
                        }
                        std::lock_guard lock(g_mutex);
                        g_line = line;
                    };

#if defined(_WIN32)
                    const std::vector<std::string> args{"fetch", "--accept-license"};
#else
                    const std::vector<std::string> args{"fetch"};
#endif
                    const os::process_result_t r = os::run_process(tool_path().string(), args, {}, forward, &g_cancel);
                    if (!r.started)
                    {
                        TAU_LOG_ERROR("TOOLCHAIN", "Could not start {}: {}", tool_path().string(), r.output);
                        return false;
                    }
                    if (r.cancelled)
                    {
                        TAU_LOG_WARN("TOOLCHAIN", "Cancelled: the toolchain's download stopped");
                        return false;
                    }
                    if (r.exit_code != 0)
                    {
                        TAU_LOG_ERROR("TOOLCHAIN", "The toolchain's download failed (exit {})", r.exit_code);
                        return false;
                    }
                    return true;
                })
                .share();
    }

    bool fetching()
    { return g_fetch.valid() && g_fetch.wait_for(std::chrono::seconds(0)) != std::future_status::ready; }

    bool fetch_succeeded() { return g_fetch.valid() && !fetching() && g_fetch.get(); }

    void cancel_fetch() { g_cancel.cancel(); }

    bool fetch_cancelled() { return g_cancel.requested.load(); }

    std::string progress()
    {
        std::lock_guard lock(g_mutex);
        return g_line;
    }

    void shutdown()
    {
        if (!fetching()) { return; }
        g_cancel.cancel();
        g_fetch.wait();
    }
} // namespace tau::editor::toolchain
