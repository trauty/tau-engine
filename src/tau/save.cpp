#include "tau/save.h"

#include "tau/assets/data.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/vfs.h"

#include "json/json.hpp"
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_time.h>
#include <SDL3/SDL_timer.h>
#include <algorithm>
#include <chrono>
#include <deque>
#include <filesystem>
#include <mutex>
#include <unordered_set>

namespace tau::save
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr std::string_view SLOT_FOLDER = "user://saves/";
        constexpr std::string_view SLOT_EXTENSION = ".save";
        constexpr std::string_view BACKUP_EXTENSION = ".bak";
        constexpr size_t MAX_SLOT_NAME = 64;
        constexpr size_t MAX_FAILED = 64;

        struct entry_t
        {
            u64 id = 0;
            fs::path path;
            std::string bytes;
        };

        // the queue and the ids; never held over file work
        std::mutex g_mutex;
        // the front one is being written; it stays readable until it is on the disk
        std::deque<entry_t> g_queue;
        u64 g_last = 0;
        u64 g_done = 0;
        // the newest MAX_FAILED
        std::vector<u64> g_failed;
        // held while files change: one writer, in order
        std::mutex g_disk;
        // files written this run; g_disk's
        std::unordered_set<std::string> g_swept;

        void add_failed(u64 id)
        {
            if (g_failed.size() == MAX_FAILED) { g_failed.erase(g_failed.begin()); }
            g_failed.push_back(id);
        }

        // temp files a killed run left beside the file (os::write_file_atomic's <file>.<pid>-<n>.tmp); a young one may
        // be another running game's
        void sweep_temps(const fs::path& path)
        {
            constexpr std::chrono::minutes YOUNG{10};
            const std::string prefix = path.filename().string() + ".";
            std::error_code ec;
            std::vector<fs::path> stale;
            for (const fs::directory_entry& entry : fs::directory_iterator(path.parent_path(), ec))
            {
                std::string name = entry.path().filename().string();
                if (!name.starts_with(prefix) || !name.ends_with(".tmp")) { continue; }
                name = name.substr(prefix.size(), name.size() - prefix.size() - 4);
                if (name.empty() || name.find_first_not_of("0123456789-") != std::string::npos) { continue; }
                const fs::file_time_type time = entry.last_write_time(ec);
                if (!ec && fs::file_time_type::clock::now() - time > YOUNG) { stale.push_back(entry.path()); }
            }
            for (const fs::path& temp : stale) { fs::remove(temp, ec); }
        }

        void write_queued()
        {
            const std::scoped_lock disk(g_disk);
            while (true)
            {
                const entry_t* entry = nullptr;
                {
                    const std::scoped_lock lock(g_mutex);
                    if (g_queue.empty()) { return; }
                    // push_back leaves it in place
                    entry = &g_queue.front();
                }
                if (!entry->path.empty() && g_swept.insert(entry->path.string()).second) { sweep_temps(entry->path); }
                // no path: no mount matched, logged
                const bool written = !entry->path.empty() &&
                                     os::write_file_atomic(entry->path, entry->bytes, {.flush = true, .backup = true});

                const std::scoped_lock lock(g_mutex);
                if (!written) { add_failed(entry->id); }
                g_done = entry->id;
                g_queue.pop_front();
            }
        }

        fs::path physical(std::string_view path) { return vfs::resolve(path); }

        std::optional<std::string> read_newest(const fs::path& path)
        {
            {
                const std::scoped_lock lock(g_mutex);
                const auto it = std::find_if(g_queue.rbegin(), g_queue.rend(),
                                             [&](const entry_t& entry) { return entry.path == path; });
                if (it != g_queue.rend()) { return it->bytes; }
            }
            return os::read_file(path);
        }

        std::optional<std::string> read_before(const fs::path& path)
        {
            // which file is the backup is settled once the queue is
            flush();
            return os::read_file(os::backup_of(path));
        }

        bool reserved(std::string_view name)
        {
            // devices on Windows, with any extension
            for (const std::string_view device : {"con", "prn", "aux", "nul"})
            {
                if (name == device) { return true; }
            }
            return name.size() == 4 && (name.starts_with("com") || name.starts_with("lpt")) && name[3] >= '0' &&
                   name[3] <= '9';
        }

        bool valid_slot(std::string_view name)
        {
            const auto fits = [](char c)
            { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'; };
            return !name.empty() && name.size() <= MAX_SLOT_NAME && std::ranges::all_of(name, fits) && !reserved(name);
        }

        // empty: no slot name, logged
        std::string slot_path(std::string_view slot)
        {
            if (!valid_slot(slot))
            {
                TAU_LOG_ERROR("SAVE", "'{}' is no slot name: a-z, 0-9, _ and -, at most {}, no device name", slot,
                              MAX_SLOT_NAME);
                return {};
            }
            return std::string(SLOT_FOLDER) + std::string(slot) + std::string(SLOT_EXTENSION);
        }

        // false: another file; the backup's slot as well
        bool slot_of(std::string_view file, std::string& name)
        {
            if (file.ends_with(BACKUP_EXTENSION)) { file.remove_suffix(BACKUP_EXTENSION.size()); }
            if (!file.ends_with(SLOT_EXTENSION)) { return false; }
            file.remove_suffix(SLOT_EXTENSION.size());
            if (!valid_slot(file)) { return false; }
            name = file;
            return true;
        }

        const reflection::type_t* save_type_of(u32 type_hash)
        {
            const reflection::type_t* type = reflection::find(type_hash);
            if (type && reflection::attr<reflection::save_version_t>(*type)) { return type; }
            TAU_LOG_ERROR("SAVE", "{} is not registered with save_type<T> in a TAU_REFLECT",
                          type ? type->key : std::string_view("the type"));
            return nullptr;
        }
    } // namespace

    write_t write_file(std::string_view path, std::string bytes)
    {
        fs::path target = physical(path);
        write_t out;
        {
            const std::scoped_lock lock(g_mutex);
            out.id = ++g_last;
            // an entry even without a path: ids finish in order
            g_queue.push_back({out.id, std::move(target), std::move(bytes)});
        }
        jobs::kick([] { write_queued(); }, nullptr, jobs::priority_e::IO);
        return out;
    }

    write_state_e state(write_t write)
    {
        const std::scoped_lock lock(g_mutex);
        if (std::ranges::find(g_failed, write.id) != g_failed.end()) { return write_state_e::FAILED; }
        return write.id > g_done ? write_state_e::PENDING : write_state_e::DONE;
    }

    bool busy()
    {
        const std::scoped_lock lock(g_mutex);
        return !g_queue.empty();
    }

    void flush() { write_queued(); }

    std::optional<std::string> read_file(std::string_view path)
    {
        const fs::path file = physical(path);
        if (std::optional<std::string> bytes = read_newest(file)) { return bytes; }
        return read_before(file);
    }

    std::optional<std::string> read_backup(std::string_view path) { return read_before(physical(path)); }

    bool remove_file(std::string_view path)
    {
        const fs::path file = physical(path);
        if (file.empty()) { return false; }
        flush();
        const std::scoped_lock disk(g_disk);
        bool removed = false;
        bool failed = false;
        // the backup first: what a crash leaves is the file, not an older save
        for (const fs::path& each : {os::backup_of(file), file})
        {
            std::error_code ec;
            removed |= fs::remove(each, ec);
            if (!ec) { continue; }
            failed = true;
            TAU_LOG_ERROR("SAVE", "Could not remove {}: {}", each.generic_string(), ec.message());
        }
        return removed && !failed;
    }

    namespace detail
    {
        std::string encode(u32 type_hash, const void* value)
        {
            const reflection::type_t* type = save_type_of(type_hash);
            if (!type) { return {}; }
            if (type->holds_entities)
            {
                TAU_LOG_ERROR("SAVE", "{} holds an entity in a nested struct, saved as none: save its guid", type->key);
            }

            const nlohmann::json doc = {
                {"type", std::string(type->key)},
                {"version", reflection::attr<reflection::save_version_t>(*type)->number},
                {"fields", data::encode(type_hash, value)},
            };
            // broken UTF-8 in a string would throw
            return doc.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        }

        result_e decode(u32 type_hash, std::string_view text, void* value)
        {
            const reflection::type_t* type = save_type_of(type_hash);
            if (!type) { return result_e::DAMAGED; }

            nlohmann::json doc = nlohmann::json::parse(text, nullptr, false);
            const auto field = [&](const char* key) -> const nlohmann::json*
            {
                const auto it = doc.is_object() ? doc.find(key) : doc.end();
                return doc.is_object() && it != doc.end() ? &*it : nullptr;
            };
            const nlohmann::json* key = field("type");
            const nlohmann::json* number = field("version");
            const nlohmann::json* fields = field("fields");
            if (!key || !key->is_string() || !number || !number->is_number_unsigned() || !fields ||
                !fields->is_object())
            {
                return result_e::DAMAGED;
            }

            const std::string saved = key->get<std::string>();
            if (saved != type->key && reflection::renamed_key(saved).value_or(saved) != type->key)
            {
                TAU_LOG_ERROR("SAVE", "Holds a '{}', read as a {}", saved, type->key);
                return result_e::DAMAGED;
            }

            const u64 from = number->get<u64>();
            const u32 current = reflection::attr<reflection::save_version_t>(*type)->number;
            if (from > current)
            {
                TAU_LOG_WARN("SAVE", "A {} of version {}, this game reads up to {}", type->key, from, current);
                return result_e::NEWER;
            }
            if (const auto* m = reflection::attr<reflection::save_migration_t>(*type); m && from < current)
            {
                m->fn(&doc["fields"], static_cast<u32>(from));
                TAU_LOG_INFO("SAVE", "A {} of version {} brought to {}", type->key, from, current);
            }

            data::decode(type_hash, value, data::parse_fields(doc["fields"]), type->key);
            return result_e::LOADED;
        }

        write_t store(std::string_view slot, u32 type_hash, const void* value)
        {
            const std::string path = slot_path(slot);
            std::string text = path.empty() ? std::string{} : encode(type_hash, value);
            if (!text.empty()) { return write_file(path, std::move(text)); }

            // logged
            const std::scoped_lock lock(g_mutex);
            const write_t out{++g_last};
            add_failed(out.id);
            if (g_queue.empty()) { g_done = out.id; }
            return out;
        }

        result_e load(std::string_view slot, u32 type_hash, void* value)
        {
            const std::string path = slot_path(slot);
            if (path.empty()) { return result_e::MISSING; }

            const fs::path file = physical(path);
            result_e result = result_e::MISSING;
            if (const std::optional<std::string> text = read_newest(file)) { result = decode(type_hash, *text, value); }
            if (result == result_e::LOADED || result == result_e::NEWER) { return result; }

            const std::optional<std::string> text = read_before(file);
            if (!text)
            {
                if (result == result_e::DAMAGED) { TAU_LOG_ERROR("SAVE", "Slot '{}' is damaged, no backup", slot); }
                return result;
            }
            const result_e before = decode(type_hash, *text, value);
            if (before == result_e::LOADED)
            {
                TAU_LOG_WARN("SAVE", "Slot '{}' is {}, its backup loaded", slot,
                             result == result_e::MISSING ? "missing" : "damaged");
                return result_e::BACKUP;
            }
            TAU_LOG_ERROR("SAVE", "Slot '{}' and its backup are not readable", slot);
            return before == result_e::NEWER ? result_e::NEWER : result_e::DAMAGED;
        }
    } // namespace detail

    std::vector<slot_t> slots()
    {
        const fs::path folder = physical(SLOT_FOLDER);
        std::vector<slot_t> out;
        // the file's over its backup's
        const auto add = [&](slot_t slot, bool newer)
        {
            const auto it = std::ranges::find(out, slot.name, &slot_t::name);
            if (it == out.end()) { out.push_back(std::move(slot)); }
            else if (newer) { *it = std::move(slot); }
        };

        std::error_code ec;
        for (const fs::directory_entry& entry : fs::directory_iterator(folder, ec))
        {
            const std::string file = entry.path().filename().string();
            slot_t slot;
            SDL_PathInfo info;
            if (!slot_of(file, slot.name) || !SDL_GetPathInfo(entry.path().string().c_str(), &info)) { continue; }
            slot.time = SDL_NS_TO_SECONDS(info.modify_time);
            slot.size = info.size;
            add(std::move(slot), !file.ends_with(BACKUP_EXTENSION));
        }
        {
            SDL_Time now = 0;
            SDL_GetCurrentTime(&now);
            const std::scoped_lock lock(g_mutex);
            for (const entry_t& entry : g_queue)
            {
                slot_t slot;
                if (entry.path.parent_path() != folder.parent_path() ||
                    !slot_of(entry.path.filename().string(), slot.name))
                {
                    continue;
                }
                slot.time = SDL_NS_TO_SECONDS(now);
                slot.size = entry.bytes.size();
                add(std::move(slot), true);
            }
        }
        std::ranges::sort(out, [](const slot_t& a, const slot_t& b)
                          { return a.time != b.time ? a.time > b.time : a.name < b.name; });
        return out;
    }

    bool exists(std::string_view slot)
    {
        const std::string path = slot_path(slot);
        if (path.empty()) { return false; }
        const fs::path file = physical(path);
        {
            const std::scoped_lock lock(g_mutex);
            if (std::ranges::find(g_queue, file, &entry_t::path) != g_queue.end()) { return true; }
        }
        std::error_code ec;
        return fs::exists(file, ec) || fs::exists(os::backup_of(file), ec);
    }

    bool erase(std::string_view slot)
    {
        const std::string path = slot_path(slot);
        return !path.empty() && remove_file(path);
    }
} // namespace tau::save
