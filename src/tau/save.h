#pragma once

#include "tau/defines.h"
#include "tau/reflection.h"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// save data in three layers, each usable without the ones above: files written safely (any bytes), reflected structs as
// text, slots of structs. Paths are vfs paths, user:// is the game's own folder. Every call works from any thread
namespace tau::save
{
    // a queued write
    struct write_t
    { u64 id = 0; };

    enum class write_state_e : u8
    {
        PENDING,
        DONE,
        // logged; the file before is still there
        FAILED,
    };

    // returns at once, a worker writes in call order: flushed to the disk, then swapped in, the file before kept beside
    // it (<path>.bak). What is queued when the engine stops is still written
    TAU_ENGINE_API write_t write_file(std::string_view path, std::string bytes);
    TAU_ENGINE_API write_state_e state(write_t write);
    // a write is under way: a "saving" icon
    TAU_ENGINE_API bool busy();
    // waits until every queued write is done
    TAU_ENGINE_API void flush();

    // what write_file last took, on the disk yet or not; the backup when only that is left; nullopt: neither
    TAU_ENGINE_API std::optional<std::string> read_file(std::string_view path);
    // the file before the last write, for one whose content turns out damaged
    TAU_ENGINE_API std::optional<std::string> read_backup(std::string_view path);
    // both; false: there was none, or one is still there (logged)
    TAU_ENGINE_API bool remove_file(std::string_view path);

    enum class result_e : u8
    {
        LOADED,
        // from the backup, the file was missing or damaged: the save before the last
        BACKUP,
        MISSING,
        // not readable, nor its backup, or another type's
        DAMAGED,
        // written by a later version of the game (save_type's version)
        NEWER,
    };
    constexpr bool ok(result_e result) { return result == result_e::LOADED || result == result_e::BACKUP; }

    namespace detail
    {
        TAU_ENGINE_API std::string encode(u32 type_hash, const void* value);
        // value: a default one, touched only when loaded
        TAU_ENGINE_API result_e decode(u32 type_hash, std::string_view text, void* value);
        TAU_ENGINE_API write_t store(std::string_view slot, u32 type_hash, const void* value);
        TAU_ENGINE_API result_e load(std::string_view slot, u32 type_hash, void* value);
    } // namespace detail

    // a value of a save_type<T> as JSON text with its type and version, empty when T is none
    template <typename T>
    std::string encode(const T& value)
    { return detail::encode(reflection::type_hash<T>(), &value); }

    // out changes only when loaded; a field the text lacks gets T's default
    template <typename T>
    result_e decode(std::string_view text, T& out)
    {
        T value{};
        const result_e result = detail::decode(reflection::type_hash<T>(), text, &value);
        if (ok(result)) { out = std::move(value); }
        return result;
    }

    // slots: one save_type<T> per name in user://saves. A name is a file name on every system: a-z, 0-9, _ and -, at
    // most 64 (another one is refused, logged)
    template <typename T>
    write_t store(std::string_view slot, const T& value)
    { return detail::store(slot, reflection::type_hash<T>(), &value); }

    // as decode, the backup when the file is missing or damaged
    template <typename T>
    result_e load(std::string_view slot, T& out)
    {
        T value{};
        const result_e result = detail::load(slot, reflection::type_hash<T>(), &value);
        if (ok(result)) { out = std::move(value); }
        return result;
    }

    struct slot_t
    {
        std::string name;
        // seconds since 1970, UTC
        i64 time = 0;
        // bytes
        u64 size = 0;
    };
    // newest first
    TAU_ENGINE_API std::vector<slot_t> slots();
    TAU_ENGINE_API bool exists(std::string_view slot);
    // as remove_file (not named remove: C's takes a file name)
    TAU_ENGINE_API bool erase(std::string_view slot);
} // namespace tau::save

namespace tau::reflection
{
    struct save_version_t
    { u32 number = 1; };

    // void Fn(nlohmann::json& fields, u32 from): saved fields of version from, tagged as saved ({"name": {"ty": kind,
    // "v": value}}), brought to the current shape before they are read
    struct save_migration_t
    { void (*fn)(void* fields, u32 from) = nullptr; };

    constexpr save_version_t version(u32 number) { return {number}; }

    namespace detail
    {
        template <typename F>
        struct save_json_of;
        template <typename J>
        struct save_json_of<void (*)(J&, u32)>
        {
            using type = J;
        };

        template <auto Fn>
        void save_migration_thunk(void* fields, u32 from)
        { Fn(*static_cast<typename save_json_of<decltype(Fn)>::type*>(fields), from); }
    } // namespace detail

    template <auto Fn>
    inline constexpr save_migration_t migration{&detail::save_migration_thunk<Fn>};

    // a struct tau::save reads and writes: save_type<progress_t>(types, version(2), migration<&migrate_progress>). New
    // and dropped fields, renamed ones (id("old")) and moved_fields need no new version: raise it for the rest
    template <typename T, typename... A>
    record_t<T> save_type(types_t& types, save_version_t version, const A&... attrs)
    { return {types, detail::define_struct<T>(types, version, attrs...)}; }
} // namespace tau::reflection
