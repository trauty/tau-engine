#include "tau/os.h"

#include "tau/defines.h"
#include "tau/log.h"

#include <SDL3/SDL_filesystem.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fmt/format.h>
#include <fstream>
#include <system_error>
#if TAU_PLATFORM_WIN
    #include <chrono>
    #include <io.h>
    #include <thread>
#else
    #include <fcntl.h>
    #include <unistd.h>
#endif

namespace tau::os
{
    namespace
    {
        // hands complete lines to the caller as output arrives
        // a partial line waits for the next read, or for the end if it is the last
        struct line_feed_t
        {
            const output_line_fn_t& on_line;
            size_t handed_out = 0; // offset of the first byte not yet passed to on_line

            void feed(const std::string& output)
            {
                if (!on_line) { return; }

                size_t end = 0;
                while ((end = output.find('\n', handed_out)) != std::string::npos)
                {
                    std::string_view line(output.data() + handed_out, end - handed_out);
                    if (!line.empty() && line.back() == '\r') { line.remove_suffix(1); }
                    on_line(line);
                    handed_out = end + 1;
                }
            }

            void finish(const std::string& output)
            {
                feed(output);
                if (on_line && handed_out < output.size())
                {
                    on_line(std::string_view(output).substr(handed_out));
                    handed_out = output.size();
                }
            }
        };

        void kill_group(void* group, bool whole_group);
        // an existing file the user may write
        bool writable(const std::filesystem::path& path);
    } // namespace

    void process_cancel_t::cancel()
    {
        std::scoped_lock lock(mutex);
        requested = true;
        if (group != nullptr) { kill_group(group, whole_group); }
    }

    void process_cancel_t::reset()
    {
        std::scoped_lock lock(mutex);
        requested = false;
    }

    void process_cancel_t::attach(void* child_group, bool child_whole_group)
    {
        std::scoped_lock lock(mutex);
        group = child_group;
        whole_group = child_whole_group;
        // cancelled before the child existed
        if (requested) { kill_group(group, whole_group); }
    }

    void process_cancel_t::detach()
    {
        std::scoped_lock lock(mutex);
        group = nullptr;
    }

    namespace { std::atomic<u32> g_failed_writes = 0; }

    u32 failed_writes() { return g_failed_writes.load(); }

    std::optional<std::string> read_file(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) { return std::nullopt; }
        // in one read, then what it does not count (a file that grew, one without a size)
        std::error_code failed;
        const std::uintmax_t size = std::filesystem::file_size(path, failed);
        std::string bytes(failed ? 0 : static_cast<size_t>(size), '\0');
        file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        bytes.resize(static_cast<size_t>(file.gcount()));
        if (file) { bytes.append(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()); }
        return bytes;
    }

    std::filesystem::path backup_of(const std::filesystem::path& path)
    {
        std::filesystem::path out = path;
        out += ".bak";
        return out;
    }

    namespace
    {
        // empty: written
        std::string write_whole(const std::filesystem::path& path, std::string_view bytes, bool flush)
        {
            errno = 0;
#if TAU_PLATFORM_WIN
            std::FILE* file = _wfopen(path.c_str(), L"wb");
#else
            std::FILE* file = std::fopen(path.c_str(), "wb");
#endif
            bool ok = file != nullptr;
            if (file)
            {
                ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
                ok = ok && std::fflush(file) == 0;
#if TAU_PLATFORM_WIN
                if (ok && flush) { ok = _commit(_fileno(file)) == 0; }
#else
                if (ok && flush) { ok = fsync(fileno(file)) == 0; }
#endif
                const i32 error = errno;
                // a full disk may only show here
                if (std::fclose(file) != 0) { ok = false; }
                else
                {
                    errno = error;
                }
            }
            if (ok) { return {}; }
            return errno != 0 ? std::error_code(errno, std::generic_category()).message() : "write failed";
        }

        std::error_code rename_over(const std::filesystem::path& from, const std::filesystem::path& to)
        {
            std::error_code ec;
            std::filesystem::rename(from, to, ec);
#if TAU_PLATFORM_WIN
            // a reader or a scanner holding the target refuses the replace for a moment
            for (u32 attempt = 0; ec && attempt < 5; attempt++)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                std::filesystem::rename(from, to, ec);
            }
#endif
            return ec;
        }

        // the renames reach the disk (Windows: NTFS journals them)
        void flush_folder([[maybe_unused]] const std::filesystem::path& folder)
        {
#if TAU_PLATFORM_LINUX
            const int fd = open(folder.empty() ? "." : folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (fd < 0) { return; }
            fsync(fd);
            close(fd);
#endif
        }
    } // namespace

    bool write_file_atomic(const std::filesystem::path& path, std::string_view bytes, const file_write_t& options)
    {
        namespace fs = std::filesystem;
        static std::atomic<u32> counter = 0;

        // through a link: the file behind it is replaced, not the link
        std::error_code ec;
        fs::path target = path;
        if (fs::is_symlink(path, ec))
        {
            const fs::path resolved = fs::canonical(path, ec);
            if (!ec) { target = resolved; }
        }

        // a rename would replace a read-only file the user protected
        const bool existed = fs::exists(target, ec);
        std::string reason = existed && !writable(target) ? "it is read-only" : "";
        if (reason.empty() && target.has_parent_path()) { fs::create_directories(target.parent_path(), ec); }

        // one temp per write: two writers of one file never share it
        fs::path temp = target;
        temp += fmt::format(".{}-{}.tmp", process_id(), counter++);

        if (reason.empty()) { reason = write_whole(temp, bytes, options.flush); }

        if (reason.empty())
        {
            // the old file's mode carries over
            if (existed) { fs::permissions(temp, fs::status(target, ec).permissions(), ec); }

            const fs::path backup = backup_of(target);
            const bool moved = options.backup && existed;
            ec = moved ? rename_over(target, backup) : std::error_code{};
            if (!ec)
            {
                ec = rename_over(temp, target);
                std::error_code undo;
                if (ec && moved) { fs::rename(backup, target, undo); }
            }
            if (ec) { reason = ec.message(); }
        }
        if (reason.empty())
        {
            if (options.flush) { flush_folder(target.parent_path()); }
            return true;
        }

        fs::remove(temp, ec);
        g_failed_writes++;
        TAU_LOG_ERROR("FILE", "Could not write {}: {}", path.generic_string(), reason);
        return false;
    }

    std::filesystem::path executable_dir()
    {
        const char* base = SDL_GetBasePath();
        if (!base) { return {}; }

        std::string dir = base;
        while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) { dir.pop_back(); }
        return dir;
    }
} // namespace tau::os

#if TAU_PLATFORM_WIN
    #include <windows.h>
namespace tau::os
{
    u64 process_id() { return GetCurrentProcessId(); }

    lib_handle_t load_lib(const char* path) { return (lib_handle_t)LoadLibraryA(path); }

    lib_handle_t find_loaded_lib(const char* name) { return (lib_handle_t)GetModuleHandleA(name); }

    void* get_proc_address(lib_handle_t lib, const char* func_name)
    { return (void*)GetProcAddress((HMODULE)lib, func_name); }

    void free_lib(lib_handle_t lib) { FreeLibrary((HMODULE)lib); }

    std::string lib_error()
    {
        const DWORD code = GetLastError();
        char* text = nullptr;
        const DWORD size =
            FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                           nullptr, code, 0, reinterpret_cast<LPSTR>(&text), 0, nullptr);
        std::string message = size ? std::string(text, size) : "error " + std::to_string(code);
        if (text) { LocalFree(text); }
        while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) { message.pop_back(); }
        return message;
    }

    void* module_base_of(const void* address)
    {
        HMODULE module = nullptr;
        const DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if (!GetModuleHandleExA(flags, static_cast<LPCSTR>(address), &module)) { return nullptr; }
        return module; // an HMODULE is its image's base address
    }

    void* module_base_of_lib(lib_handle_t lib) { return lib; }

    address_range_t module_range_of_lib(lib_handle_t lib)
    {
        if (!lib) { return {}; }
        const auto* base = static_cast<const u8*>(lib);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
        return {begin, begin + nt->OptionalHeader.SizeOfImage};
    }

    namespace
    {
        bool writable(const std::filesystem::path& path)
        {
            const DWORD attributes = GetFileAttributesW(path.c_str());
            return attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_READONLY) == 0;
        }

        void kill_group(void* group, bool whole_group)
        {
            if (whole_group) { TerminateJobObject(static_cast<HANDLE>(group), 1); }
            else
            {
                TerminateProcess(static_cast<HANDLE>(group), 1);
            }
        }
    } // namespace

    namespace
    {
        // the command line is one string on Windows but holds only the arguments, the executable is passed
        // separately so its path is never parsed as text. these are the rules CommandLineToArgvW undoes
        void append_arg(std::string& out, const std::string& arg)
        {
            if (!out.empty()) { out += ' '; }

            const bool needs_quotes = arg.empty() || arg.find_first_of(" \t\"") != std::string::npos;
            if (!needs_quotes)
            {
                out += arg;
                return;
            }

            out += '"';
            for (size_t i = 0; i < arg.size(); i++)
            {
                size_t slashes = 0;
                while (i < arg.size() && arg[i] == '\\')
                {
                    slashes++;
                    i++;
                }

                if (i == arg.size())
                {
                    // trailing backslashes would escape the closing quote
                    out.append(slashes * 2, '\\');
                    break;
                }

                if (arg[i] == '"')
                {
                    out.append(slashes * 2 + 1, '\\');
                    out += '"';
                }
                else
                {
                    out.append(slashes, '\\');
                    out += arg[i];
                }
            }
            out += '"';
        }
    } // namespace

    process_result_t run_process(const std::string& exe, const std::vector<std::string>& args,
                                 const std::string& working_dir, const output_line_fn_t& on_line,
                                 process_cancel_t* cancel)
    {
        process_result_t result;
        line_feed_t lines{on_line};

        // a path is taken as given, a bare name goes through the normal search
        // which CreateProcess only does when handed no application name
        const bool bare_name = exe.find_first_of("/\\") == std::string::npos;

        SECURITY_ATTRIBUTES sec = {};
        sec.nLength = sizeof(sec);
        sec.bInheritHandle = TRUE;

        HANDLE read_end = nullptr;
        HANDLE write_end = nullptr;
        if (!CreatePipe(&read_end, &write_end, &sec, 0)) { return result; }

        // only the write end crosses into the child
        SetHandleInformation(read_end, HANDLE_FLAG_INHERIT, 0);

        HANDLE null_in =
            CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sec, OPEN_EXISTING, 0, nullptr);
        if (null_in == INVALID_HANDLE_VALUE) { null_in = nullptr; }

        // a child started by another thread meanwhile would inherit this pipe and hold it open past our child:
        // each child inherits exactly its own handles
        HANDLE inherited[2] = {write_end, null_in};
        SIZE_T list_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &list_size);
        std::vector<u8> list_storage(list_size);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(list_storage.data());
        const bool listed = list_size > 0 && InitializeProcThreadAttributeList(list, 1, 0, &list_size);
        const bool handles_listed =
            listed && UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                                (null_in != nullptr ? 2 : 1) * sizeof(HANDLE), nullptr, nullptr);

        // the command line's first token is argv[0] to the child, leave it out and every argument shifts
        std::string command_line;
        append_arg(command_line, exe);
        for (const std::string& arg : args) { append_arg(command_line, arg); }

        STARTUPINFOEXA startup = {};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdOutput = write_end;
        startup.StartupInfo.hStdError = write_end;
        startup.StartupInfo.hStdInput = null_in;
        startup.lpAttributeList = handles_listed ? list : nullptr;

        PROCESS_INFORMATION process = {};

        // a cancellable run starts its child suspended inside a job object
        // so the child and everything it starts can be ended together
        HANDLE job = cancel != nullptr ? CreateJobObjectA(nullptr, nullptr) : nullptr;
        const DWORD flags = CREATE_NO_WINDOW | (job != nullptr ? CREATE_SUSPENDED : 0) |
                            (handles_listed ? EXTENDED_STARTUPINFO_PRESENT : 0);

        const BOOL ok = CreateProcessA(bare_name ? nullptr : exe.c_str(), command_line.data(), nullptr, nullptr, TRUE,
                                       flags, nullptr, working_dir.empty() ? nullptr : working_dir.c_str(),
                                       &startup.StartupInfo, &process);

        if (listed) { DeleteProcThreadAttributeList(list); }
        CloseHandle(write_end);
        if (null_in != nullptr) { CloseHandle(null_in); }

        if (!ok)
        {
            CloseHandle(read_end);
            if (job != nullptr) { CloseHandle(job); }
            return result;
        }

        result.started = true;

        if (cancel != nullptr)
        {
            // without a job only the child itself can be stopped, which still beats nothing
            const bool in_job = job != nullptr && AssignProcessToJobObject(job, process.hProcess);
            cancel->attach(in_job ? job : process.hProcess, in_job);
            if (job != nullptr) { ResumeThread(process.hThread); }
        }

        // drain while it runs: a child that fills the pipe blocks until someone reads it
        std::array<char, 4096> buffer;
        DWORD read = 0;
        while (ReadFile(read_end, buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr) && read > 0)
        {
            result.output.append(buffer.data(), read);
            lines.feed(result.output);
        }
        lines.finish(result.output);

        CloseHandle(read_end);
        WaitForSingleObject(process.hProcess, INFINITE);

        DWORD code = 0;
        GetExitCodeProcess(process.hProcess, &code);
        result.exit_code = static_cast<i32>(code);

        if (cancel != nullptr)
        {
            cancel->detach();
            result.cancelled = cancel->requested.load();
        }
        if (job != nullptr) { CloseHandle(job); }

        CloseHandle(process.hProcess);
        CloseHandle(process.hThread);

        return result;
    }

    lock_result_e lock_file(const std::filesystem::path& path, bool wait, file_lock_t& out)
    {
        unlock_file(out);

        std::error_code ec;
        if (path.has_parent_path()) { std::filesystem::create_directories(path.parent_path(), ec); }

        const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            TAU_LOG_ERROR("FILE", "Could not open the lock {}: error {}", path.generic_string(), GetLastError());
            return lock_result_e::FAILED;
        }

        // the whole range: overlaps any other locker's range
        OVERLAPPED overlapped = {};
        const DWORD flags = LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY);
        if (!LockFileEx(file, flags, 0, MAXDWORD, MAXDWORD, &overlapped))
        {
            const DWORD error = GetLastError();
            CloseHandle(file);
            if (error == ERROR_LOCK_VIOLATION) { return lock_result_e::BUSY; }

            TAU_LOG_ERROR("FILE", "Could not lock {}: error {}", path.generic_string(), error);
            return lock_result_e::FAILED;
        }

        out.handle = reinterpret_cast<intptr_t>(file);
        return lock_result_e::LOCKED;
    }

    void unlock_file(file_lock_t& lock)
    {
        if (lock.handle == -1) { return; }

        const HANDLE file = reinterpret_cast<HANDLE>(lock.handle);
        OVERLAPPED overlapped = {};
        UnlockFileEx(file, 0, MAXDWORD, MAXDWORD, &overlapped);
        CloseHandle(file);
        lock.handle = -1;
    }

    u64 available_memory()
    {
        MEMORYSTATUSEX status = {};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
    }
} // namespace tau::os
#elif TAU_PLATFORM_LINUX
    #include <cerrno>
    #include <csignal>
    #include <cstdint>
    #include <cstring>
    #include <dlfcn.h>
    #include <fcntl.h>
    #include <link.h>
    #include <sys/file.h>
    #include <sys/wait.h>
    #include <unistd.h>
    #include <vector>
namespace tau::os
{
    u64 process_id() { return static_cast<u64>(getpid()); }

    lib_handle_t load_lib(const char* path) { return dlopen(path, RTLD_NOW); }

    lib_handle_t find_loaded_lib(const char* name) { return dlopen(name, RTLD_NOW | RTLD_NOLOAD); }

    void* get_proc_address(lib_handle_t lib, const char* func_name) { return dlsym(lib, func_name); }

    void free_lib(lib_handle_t lib) { dlclose(lib); }

    std::string lib_error()
    {
        const char* error = dlerror();
        return error ? error : "unknown error";
    }

    void* module_base_of(const void* address)
    {
        Dl_info info = {};
        return dladdr(address, &info) != 0 ? info.dli_fbase : nullptr;
    }

    void* module_base_of_lib(lib_handle_t lib)
    {
        // a shared object is linked at 0, so where it was loaded is its base address
        link_map* map = nullptr;
        if (dlinfo(lib, RTLD_DI_LINKMAP, &map) != 0 || map == nullptr) { return nullptr; }
        return reinterpret_cast<void*>(map->l_addr);
    }

    address_range_t module_range_of_lib(lib_handle_t lib)
    {
        link_map* map = nullptr;
        if (dlinfo(lib, RTLD_DI_LINKMAP, &map) != 0 || map == nullptr) { return {}; }

        struct search_t
        {
            ElfW(Addr) base;
            address_range_t range{UINTPTR_MAX, 0};
        } search{map->l_addr};

        // the span of its loaded segments
        dl_iterate_phdr(
            [](dl_phdr_info* info, size_t, void* data)
            {
                search_t& s = *static_cast<search_t*>(data);
                if (info->dlpi_addr != s.base) { return 0; }
                for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++)
                {
                    const ElfW(Phdr) & ph = info->dlpi_phdr[i];
                    if (ph.p_type != PT_LOAD) { continue; }
                    s.range.begin = std::min<uintptr_t>(s.range.begin, info->dlpi_addr + ph.p_vaddr);
                    s.range.end = std::max<uintptr_t>(s.range.end, info->dlpi_addr + ph.p_vaddr + ph.p_memsz);
                }
                return 1;
            },
            &search);
        return search.range.end != 0 ? search.range : address_range_t{};
    }

    namespace
    {
        bool writable(const std::filesystem::path& path) { return access(path.c_str(), W_OK) == 0; }

        void kill_group(void* group, bool whole_group)
        {
            const pid_t pid = static_cast<pid_t>(reinterpret_cast<std::intptr_t>(group));
            kill(whole_group ? -pid : pid, SIGTERM);
        }
    } // namespace

    process_result_t run_process(const std::string& exe, const std::vector<std::string>& args,
                                 const std::string& working_dir, const output_line_fn_t& on_line,
                                 process_cancel_t* cancel)
    {
        process_result_t result;
        line_feed_t lines{on_line};

        // close-on-exec, else a child forked meanwhile by another thread inherits the write end
        // and read() below sees no EOF until that unrelated child and everything it started exit
        // dup2 clears the flag on the child's stdout/stderr, so its own output still arrives
        int pipe_fds[2] = {-1, -1};
        if (pipe2(pipe_fds, O_CLOEXEC) != 0) { return result; }

        // the child of a multithreaded process may only make async-signal-safe calls: no allocation after fork
        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const std::string& arg : args) { argv.push_back(const_cast<char*>(arg.c_str())); }
        argv.push_back(nullptr);

        // the child writes {step, errno} here if chdir or exec fails; a successful exec closes it (close-on-exec)
        int error_fds[2] = {-1, -1};
        if (pipe2(error_fds, O_CLOEXEC) != 0)
        {
            close(pipe_fds[0]);
            close(pipe_fds[1]);
            return result;
        }

        const pid_t pid = fork();
        if (pid < 0)
        {
            close(pipe_fds[0]);
            close(pipe_fds[1]);
            close(error_fds[0]);
            close(error_fds[1]);
            return result;
        }

        if (pid == 0)
        {
            // its own process group, so a cancel can signal it and everything it starts at once
            if (cancel != nullptr) { setpgid(0, 0); }

            close(pipe_fds[0]);
            close(error_fds[0]);
            dup2(pipe_fds[1], STDOUT_FILENO);
            dup2(pipe_fds[1], STDERR_FILENO);
            close(pipe_fds[1]);

            int failure[2] = {0, 0};
            if (!working_dir.empty() && chdir(working_dir.c_str()) != 0) { failure[0] = 1; }
            else
            {
                // execvp searches PATH for a bare name and takes a path as given, same as Windows
                execvp(exe.c_str(), argv.data());
                failure[0] = 2;
            }
            failure[1] = errno;
            [[maybe_unused]] const ssize_t written = write(error_fds[1], failure, sizeof(failure));
            _exit(127);
        }

        close(pipe_fds[1]);
        close(error_fds[1]);

        // 0 bytes: exec succeeded
        int failure[2] = {0, 0};
        ssize_t failure_bytes = 0;
        do
        {
            failure_bytes = read(error_fds[0], failure, sizeof(failure));
        } while (failure_bytes < 0 && errno == EINTR);
        close(error_fds[0]);

        if (failure_bytes == static_cast<ssize_t>(sizeof(failure)))
        {
            close(pipe_fds[0]);
            int status = 0;
            waitpid(pid, &status, 0);
            result.output = fmt::format("{} failed for {}: {}", failure[0] == 1 ? "chdir" : "exec",
                                        failure[0] == 1 ? working_dir : exe, std::strerror(failure[1]));
            return result;
        }

        result.started = true;

        if (cancel != nullptr)
        {
            setpgid(pid, pid); // also from this side: whichever runs first, the group exists
            cancel->attach(reinterpret_cast<void*>(static_cast<std::intptr_t>(pid)), true);
        }

        std::array<char, 4096> buffer;
        ssize_t read_bytes = 0;
        while ((read_bytes = read(pipe_fds[0], buffer.data(), buffer.size())) > 0)
        {
            result.output.append(buffer.data(), static_cast<size_t>(read_bytes));
            lines.feed(result.output);
        }
        lines.finish(result.output);
        close(pipe_fds[0]);

        int status = 0;
        waitpid(pid, &status, 0);
        result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;

        if (cancel != nullptr)
        {
            cancel->detach();
            result.cancelled = cancel->requested.load();
        }

        return result;
    }

    lock_result_e lock_file(const std::filesystem::path& path, bool wait, file_lock_t& out)
    {
        unlock_file(out);

        std::error_code ec;
        if (path.has_parent_path()) { std::filesystem::create_directories(path.parent_path(), ec); }

        // CLOEXEC: a child forked meanwhile would keep the lock held after this process lets go
        const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0)
        {
            TAU_LOG_ERROR("FILE", "Could not open the lock {}: {}", path.generic_string(), std::strerror(errno));
            return lock_result_e::FAILED;
        }

        int rc = 0;
        do { rc = flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)); } while (rc != 0 && errno == EINTR);

        if (rc != 0)
        {
            const int error = errno;
            close(fd);
            if (error == EWOULDBLOCK) { return lock_result_e::BUSY; }

            TAU_LOG_ERROR("FILE", "Could not lock {}: {}", path.generic_string(), std::strerror(error));
            return lock_result_e::FAILED;
        }

        out.handle = fd;
        return lock_result_e::LOCKED;
    }

    void unlock_file(file_lock_t& lock)
    {
        if (lock.handle == -1) { return; }

        const int fd = static_cast<int>(lock.handle);
        flock(fd, LOCK_UN);
        close(fd);
        lock.handle = -1;
    }

    u64 available_memory()
    {
        u64 available = 0;
        {
            std::ifstream meminfo("/proc/meminfo");
            std::string key;
            u64 kib = 0;
            std::string unit;
            while (meminfo >> key >> kib >> unit)
            {
                if (key == "MemAvailable:")
                {
                    available = kib * 1024;
                    break;
                }
            }
        }

        // a cgroup v2 limit (systemd-run MemoryMax, a container) the machine-wide figure does not see
        std::ifstream cgroup("/proc/self/cgroup");
        std::string line;
        while (std::getline(cgroup, line))
        {
            if (!line.starts_with("0::")) { continue; }

            const std::string dir = "/sys/fs/cgroup" + line.substr(3);
            u64 limit = 0;
            u64 current = 0;
            if (std::ifstream(dir + "/memory.max") >> limit && std::ifstream(dir + "/memory.current") >> current)
            {
                const u64 room = limit > current ? limit - current : 0;
                available = available == 0 ? room : std::min(available, room);
            }
        }
        return available;
    }
} // namespace tau::os
#endif
