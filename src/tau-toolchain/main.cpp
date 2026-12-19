// tau-toolchain: fills the engine folder's toolchain/<platform>/ from the pinned manifest xmake/toolchain.json
//   tau-toolchain status [--platform=windows|linux]
//   tau-toolchain fetch  [--platform=windows|linux] [--accept-license]
// a dev tool like the cooker: scripts/tau toolchain and the editor run it, games never ship it

#include "tau/defines.h"
#include "unpack.h"

#include "json/json.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
    #include <winhttp.h>
#else
    #include <cerrno>
    #include <fcntl.h>
    #include <sys/file.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace unpack = tau_toolchain::unpack;
using json = nlohmann::json;

namespace
{
#if defined(_WIN32)
    constexpr const char* HOST = "windows";
#else
    constexpr const char* HOST = "linux";
#endif

    constexpr const char* MS_LICENSE = "https://go.microsoft.com/fwlink/?LinkId=2086102";

    struct options_t
    {
        std::string command;
        std::string platform = HOST;
        bool accept_license = false;
        fs::path engine;
    };

    fs::path executable_path()
    {
#if defined(_WIN32)
        std::wstring buf(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        buf.resize(n);
        return fs::path(buf);
#else
        std::error_code ec;
        return fs::read_symlink("/proc/self/exe", ec);
#endif
    }

    // the checkout or unpacked release holding this binary
    fs::path find_engine()
    {
        for (fs::path p = executable_path().parent_path(); !p.empty(); p = p.parent_path())
        {
            std::error_code ec;
            if (fs::is_regular_file(p / "xmake" / "toolchain.json", ec)) { return p; }
            if (p == p.parent_path()) { break; }
        }
        return {};
    }

    // the stamp an item leaves: the archive's hash and the manifest's revision of what is kept from it
    std::string item_key(const json& item)
    {
        std::string key = item.value("sha256", "");
        if (item.contains("tool") && item["tool"].contains(HOST))
        {
            key += "+" + item["tool"][HOST].value("sha256", "");
        }
        key += "#" + std::to_string(item.value("revision", 0));
        return key;
    }

    // items fetched for platform on this host: an item without "hosts" only on its own platform
    std::vector<json> items_for(const json& manifest, const std::string& platform)
    {
        std::vector<json> out;
        if (!manifest.contains("platforms") || !manifest["platforms"].contains(platform)) { return out; }
        for (const json& item : manifest["platforms"][platform])
        {
            bool fits = false;
            if (item.contains("hosts"))
            {
                for (const json& h : item["hosts"]) { fits = fits || h.get<std::string>() == HOST; }
            }
            else
            {
                fits = platform == HOST;
            }
            if (fits) { out.push_back(item); }
        }
        return out;
    }

    std::string read_text(const fs::path& path)
    {
        std::string out;
        FILE* f = std::fopen(path.string().c_str(), "rb");
        if (!f) { return out; }
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { out.append(buf, n); }
        std::fclose(f);
        return out;
    }

    bool write_text(const fs::path& path, const std::string& text)
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        FILE* f = std::fopen(path.string().c_str(), "wb");
        if (!f) { return false; }
        const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
        return std::fclose(f) == 0 && ok;
    }

    bool item_current(const fs::path& root, const json& item)
    { return read_text(root / ".stamps" / item["name"].get<std::string>()) == item_key(item); }

    // what an item downloads: its archive, or xwin's packages (measured, approximate) and xwin itself
    u64 item_size(const json& item)
    {
        u64 size = item.value("size", u64(0));
        if (item.contains("tool") && item["tool"].contains(HOST)) { size += item["tool"][HOST].value("size", u64(0)); }
        return size;
    }

    // bytes under a file or folder, 0 when missing
    u64 size_of(const fs::path& path)
    {
        std::error_code ec;
        if (fs::is_regular_file(path, ec))
        {
            const std::uintmax_t n = fs::file_size(path, ec);
            return ec ? 0 : n;
        }
        u64 total = 0;
        for (fs::recursive_directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
        {
            if (it->is_regular_file(ec)) { total += it->file_size(ec); }
        }
        return total;
    }

    // every 32 MB and once at the end: "  N / M MB", "  N MB" without a total; what: a prefix ("unpacking ")
    void progress(u64 got, u64 total, u64& shown, bool last, const char* what = "")
    {
        if (last ? got == shown : got - shown < (32ull << 20)) { return; }
        shown = got;
        if (total)
        {
            std::printf("  %s%llu / %llu MB\n", what, static_cast<unsigned long long>(got >> 20),
                        static_cast<unsigned long long>(total >> 20));
        }
        else
        {
            std::printf("  %s%llu MB\n", what, static_cast<unsigned long long>(got >> 20));
        }
        std::fflush(stdout);
    }

    // ---- download -----------------------------------------------------------------------------------------------

#if defined(_WIN32)
    std::wstring widen(const std::string& s)
    {
        std::wstring out(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), static_cast<int>(out.size()));
        return out;
    }

    // total: the manifest's size, when the server sends no length
    bool download(const std::string& url, const fs::path& to, u64 total)
    {
        const std::wstring wurl = widen(url);
        URL_COMPONENTS parts{};
        parts.dwStructSize = sizeof(parts);
        wchar_t host[256] = {};
        wchar_t path[4096] = {};
        parts.lpszHostName = host;
        parts.dwHostNameLength = 256;
        parts.lpszUrlPath = path;
        parts.dwUrlPathLength = 4096;
        if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &parts)) { return false; }

        HINTERNET session = WinHttpOpen(L"tau-toolchain", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                        WINHTTP_NO_PROXY_BYPASS, 0);
        if (!session)
        {
            session = WinHttpOpen(L"tau-toolchain", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                                  WINHTTP_NO_PROXY_BYPASS, 0);
        }
        if (!session) { return false; }
        HINTERNET connect = WinHttpConnect(session, host, parts.nPort, 0);
        HINTERNET request =
            connect
                ? WinHttpOpenRequest(connect, L"GET", path, nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                     parts.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0)
                : nullptr;
        bool ok = request &&
                  WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                  WinHttpReceiveResponse(request, nullptr);

        DWORD status = 0;
        DWORD size = sizeof(status);
        if (ok)
        {
            WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
            ok = status == 200;
            if (!ok) { std::fprintf(stderr, "  HTTP %lu\n", static_cast<unsigned long>(status)); }
        }

        // the server's length checks the download; the manifest's size only shows progress
        u64 sent = 0;
        wchar_t length[32] = {};
        DWORD length_size = sizeof(length);
        if (ok && WinHttpQueryHeaders(request, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, length,
                                      &length_size, WINHTTP_NO_HEADER_INDEX))
        {
            sent = _wcstoui64(length, nullptr, 10);
        }
        if (sent) { total = sent; }

        FILE* f = ok ? _wfopen(to.wstring().c_str(), L"wb") : nullptr;
        ok = ok && f;
        u64 got = 0;
        u64 shown = 0;
        std::vector<char> buf(1 << 20);
        while (ok)
        {
            DWORD n = 0;
            if (!WinHttpReadData(request, buf.data(), static_cast<DWORD>(buf.size()), &n))
            {
                ok = false;
                break;
            }
            if (n == 0) { break; }
            ok = std::fwrite(buf.data(), 1, n, f) == n;
            got += n;
            progress(got, total, shown, false);
        }
        if (ok) { progress(got, total, shown, true); }
        if (f) { ok = std::fclose(f) == 0 && ok; }
        if (request) { WinHttpCloseHandle(request); }
        if (connect) { WinHttpCloseHandle(connect); }
        WinHttpCloseHandle(session);
        return ok && (!sent || got == sent);
    }
#else
    // argv straight to exec, false when it cannot start or fails; quiet: its output dropped; tick: about four times a
    // second while it runs
    bool run(const std::vector<std::string>& args, bool quiet = false, const std::function<void()>& tick = {})
    {
        std::fflush(stdout);
        const pid_t pid = fork();
        if (pid < 0) { return false; }
        if (pid == 0)
        {
            if (quiet)
            {
                const int null = open("/dev/null", O_WRONLY);
                dup2(null, 1);
                dup2(null, 2);
            }
            std::vector<char*> argv;
            for (const std::string& a : args) { argv.push_back(const_cast<char*>(a.c_str())); }
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }
        int status = 0;
        for (;;)
        {
            const pid_t r = waitpid(pid, &status, tick ? WNOHANG : 0);
            if (r == pid) { break; }
            if (r < 0)
            {
                if (errno != EINTR) { return false; }
                continue;
            }
            tick();
            usleep(250000);
        }
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    // the system's curl, else wget: every distribution has one; a bar on a terminal, else (the editor's log takes no
    // redraws) the file's size as it grows
    bool download(const std::string& url, const fs::path& to, u64 total)
    {
        const bool tty = isatty(2) != 0;
        const std::vector<std::string> args =
            run({"curl", "--version"}, true)
                ? std::vector<std::string>{"curl", "-fL",       "--retry", "3", tty ? "--progress-bar" : "-sS",
                                           "-o",   to.string(), url}
                : std::vector<std::string>{"wget", tty ? "-q" : "-nv", tty ? "--show-progress" : "--no-verbose",
                                           "-O",   to.string(),        url};
        if (tty) { return run(args); }
        u64 shown = 0;
        const bool ok = run(args, false, [&] { progress(size_of(to), total, shown, false); });
        if (ok) { progress(size_of(to), total, shown, true); }
        return ok;
    }
#endif

    // tick: about four times a second while it runs
    bool run_tool(const fs::path& exe, const std::vector<std::string>& args, const std::function<void()>& tick = {})
    {
#if defined(_WIN32)
        std::wstring line = L"\"" + exe.wstring() + L"\"";
        for (const std::string& a : args) { line += L" \"" + widen(a) + L"\""; }
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(exe.wstring().c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
        {
            return false;
        }
        while (WaitForSingleObject(pi.hProcess, tick ? 250 : INFINITE) == WAIT_TIMEOUT) { tick(); }
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return code == 0;
#else
        std::vector<std::string> argv{exe.string()};
        argv.insert(argv.end(), args.begin(), args.end());
        return run(argv, false, tick);
#endif
    }

    // ---- fetch --------------------------------------------------------------------------------------------------

    unpack::plan_t plan_of(const json& item, const fs::path& to)
    {
        unpack::plan_t plan;
        plan.to = to;
        plan.strip = item.value("strip", 0);
        for (const json& k : item.value("keep", json::array())) { plan.keep.push_back(k.get<std::string>()); }
        return plan;
    }

    // symbol tables nothing reads (Linux LLVM keeps them: a fifth of its binaries), by the archive's own llvm-objcopy,
    // kept for this and deleted after
    bool strip_symbols(const json& item, const fs::path& to)
    {
        if (!item.contains("strip_symbols")) { return true; }
        const json& s = item["strip_symbols"];
        const fs::path tool = to / s["tool"].get<std::string>();
        bool ok = true;
        for (const json& f : s["files"])
        {
            ok = ok && run_tool(tool, {"--strip-all", (to / f.get<std::string>()).string()});
        }
        std::error_code ec;
        fs::remove(tool, ec);
        if (!ok) { std::fprintf(stderr, "  stripping failed\n"); }
        return ok;
    }

    // downloads, checks the hash, unpacks the kept files into to; the download is deleted either way
    bool fetch_archive(const json& item, const fs::path& to, const fs::path& downloads)
    {
        const std::string url = item["url"].get<std::string>();
        const fs::path file = downloads / url.substr(url.find_last_of('/') + 1);
        std::error_code ec;
        fs::create_directories(downloads, ec);

        std::printf("  %s\n", url.c_str());
        std::fflush(stdout);
        // a cancelled fetch's partial file
        fs::remove(file, ec);
        bool ok = download(url, file, item.value("size", u64(0)));
        if (!ok) { std::fprintf(stderr, "  download failed\n"); }

        if (ok)
        {
            const std::string sha = unpack::sha256_file(file);
            ok = sha == item["sha256"].get<std::string>();
            if (!ok) { std::fprintf(stderr, "  sha-256 mismatch: got %s\n", sha.c_str()); }
        }

        if (ok)
        {
            const std::string type = item.value("type", "file");
            if (type == "file")
            {
                fs::create_directories(to.parent_path(), ec);
                fs::remove(to, ec);
                fs::rename(file, to, ec);
                if (ec) { fs::copy_file(file, to, fs::copy_options::overwrite_existing, ec); }
                ok = !ec;
#if !defined(_WIN32)
                fs::permissions(to, fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                                fs::perm_options::add, ec);
                // a Cosmopolitan binary into a plain static ELF: no shell, and no binfmt handler (wine claims MZ files)
                if (ok && item.value("assimilate", false))
                {
                    ok = run({"sh", to.string(), "--assimilate"}, true) && run({to.string(), "--version"}, true);
                    if (!ok) { std::fprintf(stderr, "  %s does not run here\n", to.string().c_str()); }
                }
#endif
            }
            else
            {
                std::printf("  unpacking\n");
                std::fflush(stdout);
                std::string error;
                unpack::plan_t plan = plan_of(item, to);
                u64 shown = 0;
                plan.progress = [&shown](u64 done, u64 total) { progress(done, total, shown, false, "unpacking "); };
                const unpack::stats_t stats = unpack::unpack_archive(file, unpack::format_of(type), plan, error);
                ok = error.empty();
                if (!ok) { std::fprintf(stderr, "  %s\n", error.c_str()); }
                else
                {
                    std::printf("  kept %u files, %llu MB\n", stats.files,
                                static_cast<unsigned long long>(stats.bytes >> 20));
                    ok = strip_symbols(item, to);
                }
            }
        }
        fs::remove(file, ec);
        return ok;
    }

    // Microsoft's C++ library and Windows SDK through xwin (fetched first, removed after)
    bool fetch_xwin(const json& item, const fs::path& to, const fs::path& downloads, const options_t& opts)
    {
        if (!opts.accept_license)
        {
            std::fprintf(stderr,
                         "  Microsoft's C++ library and Windows SDK come under Microsoft's license:\n    %s\n"
                         "  run again with --accept-license to accept it\n",
                         MS_LICENSE);
            return false;
        }

        const json& tool = item["tool"][HOST];
        const fs::path tool_dir = downloads / "xwin";
        std::error_code ec;
        fs::remove_all(tool_dir, ec);
        if (!fetch_archive(tool, tool_dir, downloads)) { return false; }

        const fs::path exe = tool_dir / (std::string(HOST) == "windows" ? "xwin.exe" : "xwin");
        const fs::path cache = downloads / "xwin-cache";
        std::vector<std::string> args{"--accept-license", "--cache-dir", cache.string(), "--http-retry", "3"};
        for (const json& a : item.value("args", json::array())) { args.push_back(a.get<std::string>()); }
        args.push_back("splat");
        args.push_back("--output");
        args.push_back(to.string());
        if (item.contains("splat_args") && item["splat_args"].contains(HOST))
        {
            for (const json& a : item["splat_args"][HOST]) { args.push_back(a.get<std::string>()); }
        }

        std::printf("  xwin splat\n");
        std::fflush(stdout);
        u64 shown = 0;
        const u64 total = item.value("size", u64(0));
        bool ok = run_tool(exe, args, [&] { progress(size_of(cache / "dl"), total, shown, false); });
        if (!ok) { std::fprintf(stderr, "  xwin failed\n"); }

        // what the builds never read: static runtimes, WinRT headers
        if (ok)
        {
            std::vector<fs::path> drop;
            for (const json& d : item.value("drop", json::array()))
            {
                for (const fs::path& p : unpack::glob(to, d.get<std::string>())) { drop.push_back(p); }
            }
            for (const fs::path& p : drop) { fs::remove_all(p, ec); }
        }

        fs::remove_all(tool_dir, ec);
        fs::remove_all(cache, ec);
        return ok;
    }

    int status(const options_t& opts, const json& manifest)
    {
        const fs::path root = opts.engine / "toolchain" / opts.platform;
        const std::vector<json> items = items_for(manifest, opts.platform);
        if (items.empty())
        {
            std::printf("no toolchain for %s on a %s host\n", opts.platform.c_str(), HOST);
            return 1;
        }
        int missing = 0;
        u64 download = 0;
        for (const json& item : items)
        {
            const std::string name = item["name"].get<std::string>();
            const bool stamped = fs::exists(root / ".stamps" / name);
            const char* state = item_current(root, item) ? "ok" : (stamped ? "outdated" : "missing");
            if (std::strcmp(state, "ok") != 0)
            {
                ++missing;
                download += item_size(item);
            }
            std::printf("%-8s %-10s %s\n", name.c_str(), state, item.value("version", "").c_str());
        }
        // the editor's prompt reads it
        if (missing)
        {
            std::printf("download %llu MB\n", static_cast<unsigned long long>((download + (1u << 20) - 1) >> 20));
        }
        return missing ? 1 : 0;
    }

    // held until the process ends: the editor and a terminal never fetch into one folder at once
    bool lock_folder(const fs::path& root)
    {
        std::error_code ec;
        fs::create_directories(root, ec);
        const fs::path file = root / ".lock";
#if defined(_WIN32)
        HANDLE h = CreateFileW(file.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        OVERLAPPED at{};
        return h != INVALID_HANDLE_VALUE &&
               LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &at);
#else
        const int fd = open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        return fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0;
#endif
    }

    int fetch(const options_t& opts, const json& manifest)
    {
        const fs::path root = opts.engine / "toolchain" / opts.platform;
        const fs::path downloads = root / ".downloads";
        const std::vector<json> items = items_for(manifest, opts.platform);
        if (items.empty())
        {
            std::fprintf(stderr, "no toolchain for %s on a %s host\n", opts.platform.c_str(), HOST);
            return 1;
        }
        if (!lock_folder(root))
        {
            std::fprintf(stderr, "another fetch into toolchain/%s is running\n", opts.platform.c_str());
            return 1;
        }

        int failed = 0;
        for (const json& item : items)
        {
            const std::string name = item["name"].get<std::string>();
            if (item_current(root, item))
            {
                std::printf("%s: up to date\n", name.c_str());
                continue;
            }
            std::printf("%s %s\n", name.c_str(), item.value("version", "").c_str());
            std::fflush(stdout);

            // a stale or half-written copy goes first; the stamp only after everything is in place
            const fs::path to = root / item["to"].get<std::string>();
            std::error_code ec;
            fs::remove(root / ".stamps" / name, ec);
            fs::remove_all(to, ec);

            const bool ok = item.value("type", "file") == "xwin" ? fetch_xwin(item, to, downloads, opts)
                                                                 : fetch_archive(item, to, downloads);
            if (!ok)
            {
                fs::remove_all(to, ec);
                ++failed;
                continue;
            }
            for (const json& link : item.value("links", json::array()))
            {
                const fs::path at = to / link[0].get<std::string>();
                fs::remove(at, ec);
#if defined(_WIN32)
                fs::copy_file(at.parent_path() / link[1].get<std::string>(), at, ec);
#else
                fs::create_symlink(link[1].get<std::string>(), at, ec);
#endif
                if (ec) { std::fprintf(stderr, "  link %s: %s\n", at.string().c_str(), ec.message().c_str()); }
            }
            write_text(root / ".stamps" / name, item_key(item));
        }

        std::error_code ec;
        fs::remove_all(downloads, ec);
        if (failed)
        {
            std::fprintf(stderr, "%d of %zu parts failed\n", failed, items.size());
            return 1;
        }
        std::printf("toolchain/%s is complete\n", opts.platform.c_str());
        return 0;
    }

    void usage()
    {
        std::fprintf(stderr, "usage: tau-toolchain status|fetch [--platform=windows|linux] [--accept-license] "
                             "[--engine=<dir>]\n");
    }
} // namespace

int main(int argc, char** argv)
{
    options_t opts;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a.rfind("--platform=", 0) == 0) { opts.platform = a.substr(11); }
        else if (a == "--accept-license") { opts.accept_license = true; }
        else if (a.rfind("--engine=", 0) == 0) { opts.engine = a.substr(9); }
        else if (a[0] != '-' && opts.command.empty()) { opts.command = a; }
        else
        {
            usage();
            return 2;
        }
    }
    if (opts.command != "status" && opts.command != "fetch")
    {
        usage();
        return 2;
    }

    if (opts.engine.empty()) { opts.engine = find_engine(); }
    const fs::path manifest_file = opts.engine / "xmake" / "toolchain.json";
    const std::string text = read_text(manifest_file);
    if (text.empty())
    {
        std::fprintf(stderr, "no manifest at %s\n", manifest_file.string().c_str());
        return 1;
    }
    const json manifest = json::parse(text, nullptr, false);
    if (manifest.is_discarded())
    {
        std::fprintf(stderr, "%s is no valid json\n", manifest_file.string().c_str());
        return 1;
    }

    return opts.command == "status" ? status(opts, manifest) : fetch(opts, manifest);
}
