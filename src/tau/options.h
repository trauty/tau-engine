#pragma once

#include "tau/defines.h"
#include "tau/reflection.h"
#include "tau/save.h"

// the player's options in one file, user://options.json: the graphics settings' user layer, the changed bindings, the
// input settings and the game's own structs (options_type<T>). Plain JSON, only what differs from the defaults: a
// changed default reaches every player who kept it. Every Play starts from the file, before the first frame; the game
// changes values from its menu and says when to save
namespace tau::options
{
    namespace detail
    {
        TAU_ENGINE_API const void* get(u32 type_hash);
        // null: the defaults
        TAU_ENGINE_API void set(u32 type_hash, const void* value);
    } // namespace detail

    // a few ns, any thread between two changes; valid until its library closes, a change shows through it
    template <typename T>
    const T& get()
    {
        if (const void* value = detail::get(reflection::type_hash<T>())) { return *static_cast<const T*>(value); }
        static const T defaults{};
        return defaults;
    }

    // at once, each field held to its range; kept past this run only by save()
    template <typename T>
    void set(const T& value)
    { detail::set(reflection::type_hash<T>(), &value); }

    template <typename T>
    void reset()
    { detail::set(reflection::type_hash<T>(), nullptr); }

    // writes the file when anything changed since it was read or written, or that write failed (save::state follows it)
    TAU_ENGINE_API save::write_t save();

    enum class graphics_e : u8
    {
        FILE,
        // the host keeps its own (the editor's Graphics Settings): the file's stay as they are
        HOST,
    };
    // the host, before each Play: everything back to the defaults, then the file (its backup when it is damaged); what
    // was not saved is gone
    TAU_ENGINE_API void load(graphics_e graphics = graphics_e::FILE);

    namespace detail { void shutdown(); } // namespace detail
} // namespace tau::options

namespace tau::reflection
{
    struct options_type_t
    {
    };

    // a struct tau::options holds; label, tooltip
    template <typename T, typename... A>
    record_t<T> options_type(types_t& types, const A&... attrs)
    { return {types, detail::define_struct<T>(types, options_type_t{}, attrs...)}; }
} // namespace tau::reflection
