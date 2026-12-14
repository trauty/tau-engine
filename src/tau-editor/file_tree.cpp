#include "tau-editor/file_tree.h"

#include "tau/log.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

#if TAU_PLATFORM_WIN
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>
#else
    #include <cerrno>
    #include <dirent.h>
    #include <fcntl.h>
    #include <poll.h>
    #include <sys/eventfd.h>
    #include <sys/inotify.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace tau::editor::file_tree
{
    namespace
    {
        using clock_t = std::chrono::steady_clock;

        // a root without events
        constexpr auto POLL_INTERVAL = std::chrono::milliseconds(250);
        // after an event, the ones that follow it are taken too: a burst lists each folder once, not per event
        constexpr auto COALESCE = std::chrono::milliseconds(10);

        struct stamp_t
        {
            i64 write_time = 0;
            u64 size = 0;

            bool operator==(const stamp_t&) const = default;
        };

        struct node_t
        {
            stamp_t stamp;
            bool is_dir = false;
        };

        // a folder's listing, exact names
        struct listed_t
        {
            std::string name;
            node_t node;
        };

        struct root_state_t
        {
            fs::path dir;
            // by rel, the root itself not in it
            std::map<std::string, node_t> nodes;
            bool polled = false;
            clock_t::time_point polled_at;
#if TAU_PLATFORM_WIN
            HANDLE handle = INVALID_HANDLE_VALUE;
            OVERLAPPED overlapped = {};
            std::vector<DWORD> buffer;
#else
            std::unordered_map<std::string, int> watch_of;
#endif
        };

        struct shared_t
        {
            std::mutex mutex;
            std::condition_variable done;
            std::shared_ptr<const tree_t> tree;
            std::vector<fs::path> changed;
            std::vector<fs::path> gone;
            std::vector<fs::path> sync_dirs;
            u64 sync_asked = 0;
            u64 sync_done = 0;
            bool stop = false;
        };

        // the thread's own after start
        struct state_t
        {
            std::vector<root_state_t> roots;
            // nothing nominated by the first walk
            bool primed = false;
            bool structure_changed = false;
            std::vector<fs::path> changed;
            std::vector<fs::path> gone;
            // (root, rel) -> recursive
            std::map<std::pair<u32, std::string>, bool> dirty;
#if TAU_PLATFORM_WIN
            HANDLE wake = nullptr;
#else
            int inotify = -1;
            int wake = -1;
            std::unordered_map<int, std::pair<u32, std::string>> watches;
#endif
        };

        shared_t g_shared;
        state_t g_state;
        // on across restarts: a reader's generation never names another tree
        u64 g_generation = 0;
        std::thread g_thread;
        bool g_running = false;

        std::string join(const std::string& dir, const std::string& name)
        { return dir.empty() ? name : dir + "/" + name; }

        fs::path path_of(const root_state_t& root, const std::string& rel)
        { return rel.empty() ? root.dir : root.dir / fs::path(rel); }

#if TAU_PLATFORM_WIN
        i64 file_time(const FILETIME& t) { return static_cast<i64>((u64(t.dwHighDateTime) << 32) | t.dwLowDateTime); }

        bool list(const fs::path& dir, std::vector<listed_t>& out)
        {
            out.clear();
            WIN32_FIND_DATAW data;
            const std::wstring pattern = (dir / L"*").wstring();
            HANDLE find = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &data, FindExSearchNameMatch, nullptr,
                                           FIND_FIRST_EX_LARGE_FETCH);
            if (find == INVALID_HANDLE_VALUE) { return GetLastError() == ERROR_FILE_NOT_FOUND; }
            do
            {
                if (std::wcscmp(data.cFileName, L".") == 0 || std::wcscmp(data.cFileName, L"..") == 0) { continue; }
                // a link to a folder is not walked into
                const bool dir_link = (data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                                      (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
                if (dir_link) { continue; }
                listed_t entry;
                entry.name = fs::path(data.cFileName).generic_string();
                entry.node.is_dir = (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
                if (!entry.node.is_dir)
                {
                    entry.node.stamp = {file_time(data.ftLastWriteTime),
                                        (u64(data.nFileSizeHigh) << 32) | data.nFileSizeLow};
                }
                out.push_back(std::move(entry));
            } while (FindNextFileW(find, &data));
            FindClose(find);
            return true;
        }

        void watch(root_state_t&, const std::string&) {}
        void unwatch(root_state_t&, const std::string&) {}

        bool issue(root_state_t& root)
        {
            constexpr DWORD FILTER = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME |
                                     FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE |
                                     FILE_NOTIFY_CHANGE_CREATION;
            return ReadDirectoryChangesW(root.handle, root.buffer.data(),
                                         static_cast<DWORD>(root.buffer.size() * sizeof(DWORD)), TRUE, FILTER, nullptr,
                                         &root.overlapped, nullptr) != 0;
        }

        void open_events(root_state_t& root)
        {
            root.handle = CreateFileW(root.dir.wstring().c_str(), FILE_LIST_DIRECTORY,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                      FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
            // 64 KiB: the most a network share takes
            root.buffer.resize(64 * 1024 / sizeof(DWORD));
            root.overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (root.handle == INVALID_HANDLE_VALUE || !root.overlapped.hEvent || !issue(root))
            {
                TAU_LOG_WARN("FILE_TREE", "No change events for {}, polling it", root.dir.generic_string());
                root.polled = true;
            }
        }

        void close_events(root_state_t& root)
        {
            if (root.handle != INVALID_HANDLE_VALUE)
            {
                if (!root.polled)
                {
                    CancelIoEx(root.handle, &root.overlapped);
                    DWORD bytes = 0;
                    GetOverlappedResult(root.handle, &root.overlapped, &bytes, TRUE);
                }
                CloseHandle(root.handle);
            }
            if (root.overlapped.hEvent) { CloseHandle(root.overlapped.hEvent); }
            root.handle = INVALID_HANDLE_VALUE;
            root.overlapped = {};
        }

        bool open_wake()
        {
            g_state.wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            return g_state.wake != nullptr;
        }

        void close_wake()
        {
            if (g_state.wake) { CloseHandle(g_state.wake); }
            g_state.wake = nullptr;
        }

        void wake() { SetEvent(g_state.wake); }

        void mark_dirty(u32 r, const std::string& rel, bool recursive);

        // a root's completed notifications: each names a path inside it, its folder is listed again
        void take_events(u32 r)
        {
            root_state_t& root = g_state.roots[r];
            DWORD bytes = 0;
            if (!GetOverlappedResult(root.handle, &root.overlapped, &bytes, FALSE)) { bytes = 0; }
            ResetEvent(root.overlapped.hEvent);

            // none: the buffer overflowed
            if (bytes == 0) { mark_dirty(r, {}, true); }
            for (DWORD at = 0; bytes != 0;)
            {
                const auto* info = reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(
                    reinterpret_cast<const u8*>(root.buffer.data()) + at);
                const std::wstring name(info->FileName, info->FileNameLength / sizeof(WCHAR));
                const fs::path parent = fs::path(name).parent_path();
                mark_dirty(r, parent.generic_string(), false);
                if (info->NextEntryOffset == 0) { break; }
                at += info->NextEntryOffset;
            }

            if (!issue(root))
            {
                TAU_LOG_WARN("FILE_TREE", "Lost the change events of {}, polling it", root.dir.generic_string());
                root.polled = true;
            }
        }

        // events, a wake or the poll interval
        void wait(std::chrono::milliseconds timeout)
        {
            std::vector<HANDLE> handles = {g_state.wake};
            std::vector<u32> roots;
            for (u32 r = 0; r < g_state.roots.size(); r++)
            {
                if (!g_state.roots[r].polled)
                {
                    handles.push_back(g_state.roots[r].overlapped.hEvent);
                    roots.push_back(r);
                }
            }
            const DWORD ms = timeout.count() < 0 ? INFINITE : static_cast<DWORD>(timeout.count());
            WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), FALSE, ms);
            for (size_t i = 0; i < roots.size(); i++)
            {
                if (WaitForSingleObject(handles[i + 1], 0) == WAIT_OBJECT_0) { take_events(roots[i]); }
            }
        }
#else
        i64 file_time(const struct stat& st) { return i64(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec; }

        bool list(const fs::path& dir, std::vector<listed_t>& out)
        {
            out.clear();
            DIR* d = opendir(dir.c_str());
            if (!d) { return false; }
            const int fd = dirfd(d);
            while (const dirent* e = readdir(d))
            {
                if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) { continue; }

                // a link to a folder is not walked into, a link to a file counts as the file
                struct stat st;
                bool is_dir = e->d_type == DT_DIR;
                if (e->d_type == DT_UNKNOWN || e->d_type == DT_LNK)
                {
                    if (fstatat(fd, e->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) { continue; }
                    is_dir = S_ISDIR(st.st_mode);
                }
                if (is_dir)
                {
                    out.push_back({
                        e->d_name, {{}, true}
                    });
                    continue;
                }
                if (fstatat(fd, e->d_name, &st, 0) != 0 || !S_ISREG(st.st_mode)) { continue; }
                out.push_back({
                    e->d_name, {{file_time(st), static_cast<u64>(st.st_size)}, false}
                });
            }
            closedir(d);
            return true;
        }

        constexpr u32 WATCH_MASK = IN_CREATE | IN_DELETE | IN_MODIFY | IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO |
                                   IN_ATTRIB | IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR | IN_DONT_FOLLOW;

        void fall_back_to_polling(root_state_t& root);

        // before the folder is listed: a file made between the two is listed and nominated again, not missed
        void watch(root_state_t& root, const std::string& rel)
        {
            if (root.polled || g_state.inotify < 0) { return; }

            const int wd = inotify_add_watch(g_state.inotify, path_of(root, rel).c_str(), WATCH_MASK);
            if (wd < 0)
            {
                if (errno == ENOENT || errno == ENOTDIR) { return; }
                TAU_LOG_WARN("FILE_TREE", "No change events for {} ({}), polling it", root.dir.generic_string(),
                             errno == ENOSPC ? "the inotify watch limit, fs.inotify.max_user_watches"
                                             : std::strerror(errno));
                fall_back_to_polling(root);
                return;
            }
            // a folder moved inside the tree keeps its watch: the descriptor now names the new place
            const u32 r = static_cast<u32>(&root - g_state.roots.data());
            g_state.watches[wd] = {r, rel};
            root.watch_of[rel] = wd;
        }

        // the folder and every one below it
        void unwatch(root_state_t& root, const std::string& rel)
        {
            const u32 r = static_cast<u32>(&root - g_state.roots.data());
            const std::string below = rel + "/";
            for (auto it = root.watch_of.begin(); it != root.watch_of.end();)
            {
                if (it->first != rel && !(rel.empty() || it->first.starts_with(below)))
                {
                    ++it;
                    continue;
                }
                // moved: the descriptor names the new place, which keeps it
                const auto w = g_state.watches.find(it->second);
                if (w != g_state.watches.end() && w->second == std::pair(r, it->first))
                {
                    inotify_rm_watch(g_state.inotify, it->second);
                    g_state.watches.erase(w);
                }
                it = root.watch_of.erase(it);
            }
        }

        void fall_back_to_polling(root_state_t& root)
        {
            unwatch(root, {});
            root.polled = true;
            root.polled_at = clock_t::now();
        }

        void open_events(root_state_t&) {}
        void close_events(root_state_t&) {}

        bool open_wake()
        {
            g_state.inotify = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
            if (g_state.inotify < 0)
            {
                TAU_LOG_WARN("FILE_TREE", "No inotify ({}), polling every folder", std::strerror(errno));
            }
            g_state.wake = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            return g_state.wake >= 0;
        }

        void close_wake()
        {
            if (g_state.inotify >= 0) { close(g_state.inotify); }
            if (g_state.wake >= 0) { close(g_state.wake); }
            g_state.inotify = -1;
            g_state.wake = -1;
            g_state.watches.clear();
        }

        void wake()
        {
            const u64 one = 1;
            [[maybe_unused]] const ssize_t written = write(g_state.wake, &one, sizeof(one));
        }

        void mark_dirty(u32 r, const std::string& rel, bool recursive);

        void take_events()
        {
            alignas(inotify_event) char buffer[64 * 1024];
            for (;;)
            {
                const ssize_t n = read(g_state.inotify, buffer, sizeof(buffer));
                if (n <= 0) { break; }
                for (ssize_t at = 0; at < n;)
                {
                    const auto* e = reinterpret_cast<const inotify_event*>(buffer + at);
                    at += static_cast<ssize_t>(sizeof(inotify_event) + e->len);

                    if (e->mask & IN_Q_OVERFLOW)
                    {
                        for (u32 r = 0; r < g_state.roots.size(); r++) { mark_dirty(r, {}, true); }
                        continue;
                    }
                    const auto w = g_state.watches.find(e->wd);
                    if (w == g_state.watches.end()) { continue; }
                    const auto [r, rel] = w->second;
                    if (e->mask & IN_IGNORED)
                    {
                        g_state.roots[r].watch_of.erase(rel);
                        g_state.watches.erase(w);
                        continue;
                    }
                    // the folder itself went: its parent's listing finds that
                    if (e->mask & (IN_DELETE_SELF | IN_MOVE_SELF))
                    {
                        const size_t slash = rel.rfind('/');
                        mark_dirty(r, slash == std::string::npos ? std::string() : rel.substr(0, slash), rel.empty());
                        continue;
                    }
                    mark_dirty(r, rel, false);
                }
            }
        }

        void wait(std::chrono::milliseconds timeout)
        {
            pollfd fds[2] = {
                {g_state.wake,    POLLIN, 0},
                {g_state.inotify, POLLIN, 0}
            };
            const int count = g_state.inotify >= 0 ? 2 : 1;
            ::poll(fds, count, static_cast<int>(timeout.count()));
            u64 value = 0;
            [[maybe_unused]] const ssize_t got = read(g_state.wake, &value, sizeof(value));
            if (g_state.inotify >= 0) { take_events(); }
        }
#endif

        void mark_dirty(u32 r, const std::string& rel, bool recursive)
        {
            bool& flag = g_state.dirty[{r, rel}];
            flag = flag || recursive;
        }

        void nominate(const root_state_t& root, const std::string& rel)
        {
            if (g_state.primed) { g_state.changed.push_back(path_of(root, rel)); }
        }

        // the node and everything below it
        void remove_subtree(root_state_t& root, const std::string& rel)
        {
            unwatch(root, rel);
            const std::string below = rel + "/";
            auto it = root.nodes.find(rel);
            if (it == root.nodes.end()) { it = root.nodes.lower_bound(below); }
            while (it != root.nodes.end() && (it->first == rel || it->first.starts_with(below)))
            {
                if (!it->second.is_dir && g_state.primed) { g_state.gone.push_back(path_of(root, it->first)); }
                it = root.nodes.erase(it);
                g_state.structure_changed = true;
            }
        }

        // the folder listed again: new and moved files nominated, missing entries gone (a folder with its subtree),
        // new folders walked whole; recursive: every folder below too
        void rescan(root_state_t& root, const std::string& rel, bool recursive)
        {
            watch(root, rel);

            std::vector<listed_t> listed;
            if (!list(path_of(root, rel), listed))
            {
                // gone, or not a folder any more: its parent's listing tells which
                if (rel.empty())
                {
                    unwatch(root, {});
                    while (!root.nodes.empty()) { remove_subtree(root, std::string(root.nodes.begin()->first)); }
                }
                return;
            }
            std::sort(listed.begin(), listed.end(),
                      [](const listed_t& a, const listed_t& b) { return a.name < b.name; });

            // the known direct children, by the same order
            std::vector<std::string> known;
            const std::string prefix = rel.empty() ? std::string() : rel + "/";
            for (auto it = root.nodes.lower_bound(prefix); it != root.nodes.end() && it->first.starts_with(prefix);)
            {
                const size_t slash = it->first.find('/', prefix.size());
                if (slash == std::string::npos)
                {
                    known.push_back(it->first.substr(prefix.size()));
                    ++it;
                    continue;
                }
                it = root.nodes.lower_bound(it->first.substr(0, slash) + "0");
            }

            for (const std::string& name : known)
            {
                if (!std::binary_search(listed.begin(), listed.end(), listed_t{name, {}},
                                        [](const listed_t& a, const listed_t& b) { return a.name < b.name; }))
                {
                    remove_subtree(root, join(rel, name));
                }
            }

            std::vector<std::string> folders;
            for (const listed_t& entry : listed)
            {
                const std::string child = join(rel, entry.name);
                const auto it = root.nodes.find(child);
                if (it != root.nodes.end() && it->second.is_dir != entry.node.is_dir) { remove_subtree(root, child); }

                const auto [at, added] = root.nodes.try_emplace(child, entry.node);
                if (added) { g_state.structure_changed = true; }
                if (entry.node.is_dir)
                {
                    if (added || recursive) { folders.push_back(child); }
                    continue;
                }
                if (added || !(at->second.stamp == entry.node.stamp))
                {
                    at->second.stamp = entry.node.stamp;
                    nominate(root, child);
                }
            }
            for (const std::string& folder : folders) { rescan(root, folder, true); }
        }

        void process_dirty()
        {
            // a recursive listing covers the folders below it
            std::pair<u32, std::string> covered = {~0u, {}};
            for (const auto& [key, recursive] : g_state.dirty)
            {
                const auto& [r, rel] = key;
                const bool inside = covered.first == r && (covered.second.empty() || rel == covered.second ||
                                                           rel.starts_with(covered.second + "/"));
                if (inside) { continue; }
                rescan(g_state.roots[r], rel, recursive);
                if (recursive) { covered = key; }
            }
            g_state.dirty.clear();
        }

        std::shared_ptr<const tree_t> snapshot()
        {
            auto tree = std::make_shared<tree_t>();
            tree->generation = ++g_generation;
            for (const root_state_t& root : g_state.roots)
            {
                root_t& out = tree->roots.emplace_back();
                out.dir = root.dir;
                out.entries.reserve(root.nodes.size());
                for (const auto& [rel, node] : root.nodes) { out.entries.push_back({rel, node.is_dir}); }
            }
            return tree;
        }

        void publish(u64 sync_ticket)
        {
            std::shared_ptr<const tree_t> tree;
            if (std::exchange(g_state.structure_changed, false)) { tree = snapshot(); }

            std::lock_guard lock(g_shared.mutex);
            if (tree) { g_shared.tree = std::move(tree); }
            g_shared.changed.insert(g_shared.changed.end(), g_state.changed.begin(), g_state.changed.end());
            g_shared.gone.insert(g_shared.gone.end(), g_state.gone.begin(), g_state.gone.end());
            g_shared.sync_done = std::max(g_shared.sync_done, sync_ticket);
            g_state.changed.clear();
            g_state.gone.clear();
            g_shared.done.notify_all();
        }

        // a path inside a root, null outside every one
        std::optional<std::pair<u32, std::string>> locate(const fs::path& path)
        {
            for (u32 r = 0; r < g_state.roots.size(); r++)
            {
                const fs::path rel =
                    path.lexically_normal().lexically_relative(g_state.roots[r].dir.lexically_normal());
                const std::string text = rel.generic_string();
                if (rel.empty() || text.starts_with("..")) { continue; }
                return std::pair(r, text == "." ? std::string() : text);
            }
            return std::nullopt;
        }

        void run()
        {
            for (;;)
            {
                std::chrono::milliseconds timeout(-1);
                const clock_t::time_point now = clock_t::now();
                for (const root_state_t& root : g_state.roots)
                {
                    if (!root.polled) { continue; }
                    const auto left =
                        std::chrono::duration_cast<std::chrono::milliseconds>(root.polled_at + POLL_INTERVAL - now);
                    const auto wait_for = std::max(left, std::chrono::milliseconds(0));
                    timeout = timeout.count() < 0 ? wait_for : std::min(timeout, wait_for);
                }
                wait(timeout);
                if (!g_state.dirty.empty()) { wait(COALESCE); }

                std::vector<fs::path> sync_dirs;
                u64 ticket = 0;
                {
                    std::lock_guard lock(g_shared.mutex);
                    if (g_shared.stop) { return; }
                    sync_dirs.swap(g_shared.sync_dirs);
                    ticket = g_shared.sync_asked;
                }
#if !TAU_PLATFORM_WIN
                // a sync's writes are in the queue already: inotify queues an event within the write
                if (ticket != 0 && g_state.inotify >= 0) { take_events(); }
#endif
                for (const fs::path& dir : sync_dirs)
                {
                    if (const auto at = locate(dir)) { mark_dirty(at->first, at->second, false); }
                }
                for (u32 r = 0; r < g_state.roots.size(); r++)
                {
                    root_state_t& root = g_state.roots[r];
                    if (root.polled && clock_t::now() >= root.polled_at + POLL_INTERVAL)
                    {
                        root.polled_at = clock_t::now();
                        mark_dirty(r, {}, true);
                    }
                }

                process_dirty();
                publish(ticket);
            }
        }
    } // namespace

    void start(std::span<const fs::path> roots)
    {
        stop();

        g_state = {};
        if (!open_wake())
        {
            TAU_LOG_ERROR("FILE_TREE", "Could not make the watcher's wake handle, folders are not watched");
            close_wake();
            return;
        }
        for (const fs::path& dir : roots)
        {
            root_state_t& root = g_state.roots.emplace_back();
            root.dir = dir;
#if !TAU_PLATFORM_WIN
            root.polled = g_state.inotify < 0;
#endif
            root.polled_at = clock_t::now();
        }
        // events first, then the walk: nothing written between the two is missed
        const clock_t::time_point walk_start = clock_t::now();
        size_t files = 0;
        size_t folders = 0;
        for (root_state_t& root : g_state.roots)
        {
            open_events(root);
            rescan(root, {}, true);
            for (const auto& [rel, node] : root.nodes) { node.is_dir ? folders++ : files++; }
        }
        TAU_LOG_INFO("FILE_TREE", "{} files in {} folders, walked in {:.1f} ms", files, folders,
                     std::chrono::duration<f64, std::milli>(clock_t::now() - walk_start).count());
        g_state.primed = true;
        g_state.structure_changed = true;

        {
            std::lock_guard lock(g_shared.mutex);
            g_shared.stop = false;
            g_shared.changed.clear();
            g_shared.gone.clear();
            g_shared.sync_dirs.clear();
            g_shared.sync_asked = 0;
            g_shared.sync_done = 0;
        }
        publish(0);

        g_running = true;
        g_thread = std::thread(&run);
    }

    void stop()
    {
        if (!g_running) { return; }
        {
            std::lock_guard lock(g_shared.mutex);
            g_shared.stop = true;
        }
        wake();
        g_thread.join();
        g_running = false;

        for (root_state_t& root : g_state.roots) { close_events(root); }
        close_wake();
        g_state = {};

        std::lock_guard lock(g_shared.mutex);
        g_shared.tree.reset();
        g_shared.changed.clear();
        g_shared.gone.clear();
        g_shared.done.notify_all();
    }

    std::shared_ptr<const tree_t> tree()
    {
        std::lock_guard lock(g_shared.mutex);
        return g_shared.tree;
    }

    void take_changes(std::vector<fs::path>& changed, std::vector<fs::path>& gone)
    {
        std::lock_guard lock(g_shared.mutex);
        changed.insert(changed.end(), g_shared.changed.begin(), g_shared.changed.end());
        gone.insert(gone.end(), g_shared.gone.begin(), g_shared.gone.end());
        g_shared.changed.clear();
        g_shared.gone.clear();
    }

    void sync(std::span<const fs::path> dirs)
    {
        if (!g_running) { return; }

        std::unique_lock lock(g_shared.mutex);
        g_shared.sync_dirs.insert(g_shared.sync_dirs.end(), dirs.begin(), dirs.end());
        const u64 ticket = ++g_shared.sync_asked;
        lock.unlock();
        wake();
        lock.lock();
        g_shared.done.wait(lock, [&] { return g_shared.sync_done >= ticket; });
    }
} // namespace tau::editor::file_tree
