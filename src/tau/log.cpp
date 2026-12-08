#include "log.h"

#include "tau/defines.h"

#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <ostream>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef TAU_PLATFORM_WIN
    #include <windows.h>
    #include <wtypes.h>
#endif

namespace tau::log
{
    namespace
    {
        struct log_msg_t
        {
            std::string text;
            bool to_console;
        };

        std::atomic<level_e> crt_level = level_e::LOG_INFO;

        // the file and its rotation state: the worker writes, to_file opens, a FATAL without a worker writes
        std::mutex file_mutex;
        std::ofstream log_file;
        std::string base_log_path;
        u32_t crt_file_index = 0;
        size_t crt_file_size = 0;
        std::atomic<size_t> max_file_size = 5 * 1024 * 1024;
        // read without the file lock: whether a line also queues its file copy
        std::atomic<bool> file_open = false;

        // queued_seq counts lines queued, written_seq the ones the worker wrote and flushed (both under queue_mutex)
        std::mutex queue_mutex;
        std::condition_variable queue_vc;
        std::condition_variable written_cv;
        std::queue<log_msg_t> msg_queue;
        u64_t queued_seq = 0;
        u64_t written_seq = 0;
        bool is_running = false;
        std::thread worker;

        // a FATAL waits this long for the worker, then returns anyway (it aborts next)
        constexpr std::chrono::seconds FATAL_FLUSH_WAIT{2};

        // the ring a UI reads. history_next_seq counts every line ever kept
        // so a reader's cursor stays meaningful after old lines are dropped off the front
        std::mutex history_mutex;
        std::deque<entry_t> history;
        std::atomic<size_t> history_capacity = 0;
        u64_t history_next_seq = 0;

        const char* level_names[] = {"TRACE", "DEBUG", "INFO", "WARN", "ERROR", "FATAL"};
        const char* ansi_level_colors[] = {
            "\033[90m", // TRACE gray
            "\033[36m", // DEBUG cyan
            "\033[37m", // INFO white
            "\033[33m", // WARN yellow
            "\033[31m", // ERROR red
            "\033[91m"  // FATAL bright red
        };

        const char* ansi_color_reset = "\033[0m";

        std::string rotated_log_path(u32_t index)
        {
            std::filesystem::path path(base_log_path);

            std::string stem = path.stem().string();
            std::string ext = path.extension().string();
            std::filesystem::path parent = path.parent_path();

            std::ostringstream oss;
            oss << stem << "_" << std::setw(3) << std::setfill('0') << index << ext;
            return (parent / oss.str()).string();
        }

        // file_mutex held
        bool open_new_log_file()
        {
            if (log_file.is_open()) log_file.close();

            // the file is appended to across runs: skip the ones already full, or each run (and every batch) would
            // append to all of them on its way to the newest
            std::string path_to_open;
            while (true)
            {
                path_to_open = crt_file_index == 0 ? base_log_path : rotated_log_path(crt_file_index);
                std::error_code ec;
                const uintmax_t size = std::filesystem::file_size(path_to_open, ec);
                if (ec || size < max_file_size.load(std::memory_order_relaxed)) { break; }
                crt_file_index++;
            }

            std::filesystem::create_directories(std::filesystem::path(path_to_open).parent_path());

            log_file.open(path_to_open, std::ios::out | std::ios::app);
            if (!log_file.is_open()) { return false; }

            log_file.seekp(0, std::ios::end);
            crt_file_size = (size_t)log_file.tellp();

            return true;
        }

        std::string format_line(level_e level, const char* category, std::string_view msg, bool include_date)
        {
            std::chrono::time_point cur_time = time_point_cast<std::chrono::seconds>(std::chrono::system_clock::now());
            std::string time_str;

            if (include_date) { time_str = fmt::format("{:%Y-%m-%d %H:%M:%S}", cur_time); }
            else
            {
                time_str = fmt::format("{:%H:%M:%S}", cur_time);
            }

            return fmt::format("[{}] [{}] [{}] {}", time_str, level_names[(u8)level], category, msg);
        }

        void write_batch(std::queue<log_msg_t>& batch)
        {
            const std::scoped_lock lock(file_mutex);

            bool wrote_console = false;
            bool wrote_file = false;
            while (!batch.empty())
            {
                const log_msg_t msg = std::move(batch.front());
                batch.pop();

                if (msg.to_console)
                {
                    std::cout << msg.text << "\n";
                    wrote_console = true;
                    continue;
                }

                if (!log_file.is_open()) { continue; }

                log_file << msg.text << "\n";
                crt_file_size += msg.text.size() + 1;
                wrote_file = true;

                if (crt_file_size >= max_file_size.load(std::memory_order_relaxed))
                {
                    log_file.flush();
                    crt_file_index++;
                    if (!open_new_log_file()) { file_open.store(false, std::memory_order_release); }
                }
            }

            // once per batch: a pipe (the cooker under the editor) is block buffered and readers see nothing until exit
            if (wrote_console) { std::cout.flush(); }
            if (wrote_file && log_file.is_open()) { log_file.flush(); }
        }

#if TAU_PLATFORM_WIN
        // Windows consoles need escape sequence processing enabled manually
        void setup_ansi_console_colors_windows()
        {
            HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
            if (h_out == INVALID_HANDLE_VALUE) return;

            DWORD dw_mode = 0;
            if (!GetConsoleMode(h_out, &dw_mode)) return;

            dw_mode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            SetConsoleMode(h_out, dw_mode);
        }
#endif

    } // namespace

    void set_level(level_e level) { crt_level.store(level, std::memory_order_relaxed); }

    bool enabled(level_e level) { return level >= crt_level.load(std::memory_order_relaxed); }

    bool parse_level(std::string_view name, level_e& out)
    {
        static constexpr std::string_view names[] = {"trace", "debug", "info", "warn", "error", "fatal"};
        for (size_t i = 0; i < std::size(names); i++)
        {
            if (name == names[i])
            {
                out = static_cast<level_e>(i);
                return true;
            }
        }
        return false;
    }

    void set_max_file_size(size_t new_max_file_size)
    { max_file_size.store(new_max_file_size, std::memory_order_relaxed); }

    std::string strip_ansi(std::string_view text)
    {
        std::string out;
        out.reserve(text.size());

        for (std::size_t i = 0; i < text.size(); i++)
        {
            if (text[i] != '\x1b')
            {
                out += text[i];
                continue;
            }

            // CSI: ESC [ parameters, then one final byte in @..~
            // colour codes end in 'm' but cursor controls do not, so stopping at the next 'm' would eat real text
            if (i + 1 < text.size() && text[i + 1] == '[')
            {
                i += 2;
                while (i < text.size() && (text[i] < '@' || text[i] > '~')) { i++; }
            }
            else if (i + 1 < text.size())
            {
                i++; // a two byte escape
            }
        }

        if (!out.empty() && out.back() == '\r') { out.pop_back(); }
        return out;
    }

    void set_history_capacity(size_t max_lines)
    {
        history_capacity.store(max_lines, std::memory_order_relaxed);

        std::scoped_lock lock(history_mutex);
        while (max_lines > 0 && history.size() > max_lines) { history.pop_front(); }
        if (max_lines == 0) { history.clear(); }
    }

    void read_history(u64_t& cursor, std::vector<entry_t>& out)
    {
        std::scoped_lock lock(history_mutex);

        const u64_t oldest = history_next_seq - history.size();
        const u64_t first = (cursor < oldest) ? oldest : cursor;

        for (u64_t seq = first; seq < history_next_seq; seq++) { out.push_back(history[seq - oldest]); }

        cursor = history_next_seq;
    }

    bool to_file(const std::string& path)
    {
        std::filesystem::path fs_path(path);

        // an extension names the file itself, anything else is the directory for a dated file
        // make the directory from the parent: from the whole path, a file name created a directory with that name
        if (!fs_path.has_extension())
        {
            const std::chrono::time_point cur_time =
                time_point_cast<std::chrono::seconds>(std::chrono::system_clock::now());
            fs_path /= fmt::format("{:%Y-%m-%d}_log.txt", cur_time);
        }

        std::error_code ec;
        std::filesystem::create_directories(fs_path.parent_path(), ec);

        const std::scoped_lock lock(file_mutex);
        base_log_path = fs_path.string();
        crt_file_index = 0;
        if (!open_new_log_file())
        {
            file_open.store(false, std::memory_order_release);
            return false;
        }

        // the file is appended to across runs, so mark where each one starts
        const std::chrono::time_point started = time_point_cast<std::chrono::seconds>(std::chrono::system_clock::now());
        log_file << fmt::format("---- session started {:%Y-%m-%d %H:%M:%S} ----", started) << std::endl;
        if (!log_file)
        {
            // opened but not writable (a full disk, a read-only mount)
            log_file.close();
            file_open.store(false, std::memory_order_release);
            return false;
        }

        file_open.store(true, std::memory_order_release);
        return true;
    }

    void write(level_e level, const char* category, std::string_view msg)
    {
        if (!enabled(level)) return;

        if (const size_t capacity = history_capacity.load(std::memory_order_relaxed); capacity > 0)
        {
            std::scoped_lock lock(history_mutex);

            history.push_back({level, category != nullptr ? category : "", std::string(msg)});
            history_next_seq++;

            while (history.size() > capacity) { history.pop_front(); }
        }

        log_msg_t console_msg{
            ansi_level_colors[(u8)level] + format_line(level, category, msg, false) + ansi_color_reset, true};
        const bool to_file = file_open.load(std::memory_order_acquire);
        log_msg_t file_msg{to_file ? format_line(level, category, msg, true) : std::string{}, false};

        // a FATAL is followed by abort(): it goes behind the lines queued before it and returns once all are written
        // without a worker (before init, after shutdown) the caller writes the queue itself
        std::unique_lock lock(queue_mutex);
        msg_queue.push(std::move(console_msg));
        if (to_file) { msg_queue.push(std::move(file_msg)); }
        queued_seq += to_file ? 2 : 1;

        if (level != level_e::LOG_FATAL)
        {
            lock.unlock();
            queue_vc.notify_one();
            return;
        }

        if (!is_running)
        {
            std::queue<log_msg_t> batch;
            std::swap(batch, msg_queue);
            written_seq = queued_seq;
            lock.unlock();
            write_batch(batch);
            return;
        }

        const u64_t seq = queued_seq;
        queue_vc.notify_one();
        written_cv.wait_for(lock, FATAL_FLUSH_WAIT, [seq] { return written_seq >= seq || !is_running; });
    }

    void init()
    {
        {
            const std::scoped_lock lock(queue_mutex);
            if (is_running) { return; }
            is_running = true;
        }
#if TAU_PLATFORM_WIN
        setup_ansi_console_colors_windows();
#endif
        worker = std::thread(
            []
            {
                while (true)
                {
                    std::queue<log_msg_t> batch;
                    u64_t batch_end = 0;

                    {
                        std::unique_lock lock(queue_mutex);
                        queue_vc.wait(lock, [] { return !msg_queue.empty() || !is_running; });

                        if (!is_running && msg_queue.empty()) { break; }
                        std::swap(batch, msg_queue);
                        batch_end = queued_seq;
                    }

                    write_batch(batch);

                    {
                        const std::scoped_lock lock(queue_mutex);
                        written_seq = batch_end;
                    }
                    written_cv.notify_all();
                }
            });
    }

    void shutdown()
    {
        {
            const std::lock_guard<std::mutex> lock(queue_mutex);
            is_running = false;
        }

        queue_vc.notify_all();
        written_cv.notify_all();
        if (worker.joinable()) worker.join();
    }

} // namespace tau::log
