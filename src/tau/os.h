#pragma once

#include "defines.h"

#include <atomic>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// registration APIs: names the registering module
#if defined(_MSC_VER)
    #include <intrin.h>
    #define TAU_CALLER_ADDRESS() _ReturnAddress()
    #define TAU_NOINLINE __declspec(noinline)
#else
    #define TAU_CALLER_ADDRESS() __builtin_return_address(0)
    #define TAU_NOINLINE __attribute__((noinline))
#endif

namespace tau::os
{
    using lib_handle_t = void*;

    TAU_ENGINE_API lib_handle_t load_lib(const char* path);
    // never loads
    TAU_ENGINE_API lib_handle_t find_loaded_lib(const char* name);
    TAU_ENGINE_API void* get_proc_address(lib_handle_t lib, const char* func_name);
    TAU_ENGINE_API void free_lib(lib_handle_t lib);
    TAU_ENGINE_API std::string lib_error();

    // image base, nullptr if none
    TAU_ENGINE_API void* module_base_of(const void* address);
    TAU_ENGINE_API void* module_base_of_lib(lib_handle_t lib);

    struct address_range_t
    {
        uintptr_t begin = 0;
        uintptr_t end = 0;
    };
    // {0, 0} if unknown
    TAU_ENGINE_API address_range_t module_range_of_lib(lib_handle_t lib);

    struct process_result_t
    {
        bool started = false; // false: output says why (Linux: chdir / exec errno)
        i32 exit_code = -1;
        std::string output; // stdout + stderr interleaved
        bool cancelled = false;
    };

    // stops a run_process from another thread: kills the child's whole group
    // (xmake's compilers would hold the output pipe open); any time, reset() re-arms
    struct process_cancel_t
    {
        std::mutex mutex;
        std::atomic<bool> requested = false;
        void* group = nullptr;
        bool whole_group = false;

        TAU_ENGINE_API void cancel();
        TAU_ENGINE_API void reset();
        // run_process's side: job object, process group, or the child alone
        TAU_ENGINE_API void attach(void* child_group, bool child_whole_group);
        TAU_ENGINE_API void detach();
    };

    using output_line_fn_t = std::function<void(std::string_view line)>;

    // argv straight to the OS: no shell, no quoting, no console window; bare exe looked up on PATH
    // on_line: each line as printed, on the calling thread
    TAU_ENGINE_API process_result_t run_process(const std::string& exe, const std::vector<std::string>& args,
                                                const std::string& working_dir = {},
                                                const output_line_fn_t& on_line = {},
                                                process_cancel_t* cancel = nullptr);

    TAU_ENGINE_API u64 process_id();

    // the whole file; nullopt when it cannot be opened
    TAU_ENGINE_API std::optional<std::string> read_file(const std::filesystem::path& path);

    struct file_write_t
    {
        // on the disk when it returns (a power cut keeps the old file or the new one, never neither): 1-50 ms
        bool flush = false;
        // the file before stays as backup_of(path); a crash between the two renames leaves only that
        bool backup = false;
    };

    // temp file beside the target, renamed over it: a crash, kill or full disk keeps the old file
    // makes missing parent folders; false: logged, the target untouched
    TAU_ENGINE_API bool write_file_atomic(const std::filesystem::path& path, std::string_view bytes,
                                          const file_write_t& options = {});
    inline bool write_file_atomic(const std::filesystem::path& path, std::span<const u8> bytes)
    { return write_file_atomic(path, std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size())); }
    // <path>.bak
    TAU_ENGINE_API std::filesystem::path backup_of(const std::filesystem::path& path);
    // failed writes since the start: a tool fails its run on any
    TAU_ENGINE_API u32 failed_writes();

    // exclusive, held until unlock or the process ends (a killed holder frees it), never inherited by children
    // flock / LockFileEx: the lock xmake's io.openlock takes
    struct file_lock_t
    { intptr_t handle = -1; };

    enum class lock_result_e
    {
        LOCKED,
        BUSY,   // wait = false only
        FAILED, // logged
    };

    // makes the file and its folders
    TAU_ENGINE_API lock_result_e lock_file(const std::filesystem::path& path, bool wait, file_lock_t& out);
    TAU_ENGINE_API void unlock_file(file_lock_t& lock);

    // physical memory free for a new allocation without swapping, 0 if unknown
    TAU_ENGINE_API u64 available_memory();

    // the running binary's folder, empty if unknown
    TAU_ENGINE_API std::filesystem::path executable_dir();
} // namespace tau::os
