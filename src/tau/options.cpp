#include "tau/options.h"

#include "tau/input.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/reflection_json.h"
#include "tau/render/settings.h"

#include "json/json.hpp"
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace tau::options
{
    namespace
    {
        constexpr std::string_view FILE_PATH = "user://options.json";
        constexpr u32 MAX_TYPES = 64;

        // a type's value: made by its first read, changed in place, freed with its library
        struct entry_t
        {
            std::atomic<u32> type_hash = 0;
            std::atomic<void*> value = nullptr;
            reflection::value_t owned;
            void* module_base = nullptr;
        };

        // entries are only added: reads take no lock
        std::array<entry_t, MAX_TYPES> g_entries;
        std::atomic<u32> g_count = 0;
        std::mutex g_mutex;

        // the file as read or last written; sections of types this build lacks stay in it
        nlohmann::json g_doc = nlohmann::json::object();
        save::write_t g_write;
        graphics_e g_graphics = graphics_e::FILE;

        struct detached_t
        {
            void* module_base = nullptr;
            reflection::value_t value;
        };
        std::vector<detached_t> g_detached;

        nlohmann::json parse_object(std::string_view text)
        {
            nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
            return json.is_object() ? json : nlohmann::json::object();
        }

        nlohmann::json section(std::string_view key)
        {
            const auto it = g_doc.find(key);
            return it != g_doc.end() && it->is_object() ? *it : nlohmann::json::object();
        }

        void clamp(reflection::ref_t value)
        {
            std::vector<reflection::clamped_field_t> fields;
            reflection::clamp_fields(value, fields);
            for (const reflection::clamped_field_t& f : fields)
            {
                if (f.changed)
                {
                    TAU_LOG_WARN("OPTIONS", "{}.{}: {} is out of range, {}", value.type->key, f.path, f.before,
                                 f.after);
                }
            }
        }

        // over value's defaults
        void apply(reflection::ref_t value, const nlohmann::json& saved, std::string_view key)
        {
            std::vector<std::string> rejected;
            reflection_json::apply(value, saved, &rejected);
            for (const std::string& r : rejected) { TAU_LOG_WARN("OPTIONS", "{}: '{}' not taken", key, r); }
            clamp(value);
        }

        // the engine's own sections
        struct section_t
        {
            const char* key;
            // {}: none in the file
            void (*load)(const nlohmann::json& saved);
            // {}: nothing to keep
            nlohmann::json (*save)();
        };

        void load_graphics(const nlohmann::json& saved)
        {
            // none: what the start resolved stays
            if (!saved.empty()) { renderer::settings::load_user(saved.dump()); }
        }

        nlohmann::json save_graphics()
        {
            nlohmann::json out = parse_object(renderer::settings::save_user());
            if (out.value("values", nlohmann::json::object()).empty()) { out.erase("values"); }
            return out;
        }

        void load_input(const nlohmann::json& saved)
        {
            const input::input_settings_t defaults;
            input::set_default_settings(defaults);
            input::input_settings_t value;
            apply(reflection::ref_of(value), saved, "input");
            input::set_settings(value);
        }

        nlohmann::json save_input()
        {
            return reflection_json::diff(reflection::cref_of(input::settings()),
                                         reflection::cref_of(input::default_settings()));
        }

        void load_bindings(const nlohmann::json& saved)
        {
            input::reset_bindings();
            if (!saved.empty()) { input::load_bindings(saved.dump()); }
        }

        nlohmann::json save_bindings() { return parse_object(input::save_bindings()); }

        constexpr section_t GRAPHICS = {"graphics", &load_graphics, &save_graphics};
        constexpr section_t SECTIONS[] = {
            {"input",    &load_input,    &save_input   },
            {"bindings", &load_bindings, &save_bindings},
        };

        void put(nlohmann::json& doc, std::string_view key, nlohmann::json value)
        {
            if (value.empty()) { doc.erase(std::string(key)); }
            else
            {
                doc[std::string(key)] = std::move(value);
            }
        }

        // locked; null: no options type
        const reflection::type_t* type_of(u32 type_hash)
        {
            const reflection::type_t* type = reflection::find(type_hash);
            return type && reflection::attr<reflection::options_type_t>(*type) ? type : nullptr;
        }

        // locked: a fresh value as the file has it
        reflection::value_t value_from_file(const reflection::type_t& type)
        {
            reflection::value_t value(&type);
            apply(value.ref(), section(type.key), type.key);
            return value;
        }

        // locked; the type is registered
        void* make(const reflection::type_t& type)
        {
            const u32 count = g_count.load(std::memory_order_relaxed);
            u32 i = 0;
            while (i < count && g_entries[i].type_hash.load(std::memory_order_relaxed) != type.hash) { i++; }
            if (i == MAX_TYPES)
            {
                TAU_LOG_ERROR("OPTIONS", "More than {} option types, {} keeps its defaults", MAX_TYPES, type.key);
                return nullptr;
            }

            entry_t& entry = g_entries[i];
            // another thread's first read
            if (void* value = entry.value.load(std::memory_order_relaxed)) { return value; }
            entry.owned = value_from_file(type);
            entry.module_base = os::module_base_of(reinterpret_cast<const void*>(type.ops.destroy));
            entry.value.store(entry.owned.data(), std::memory_order_release);
            entry.type_hash.store(type.hash, std::memory_order_relaxed);
            if (i == count) { g_count.store(count + 1, std::memory_order_release); }
            return entry.owned.data();
        }

        // the next read makes them again, from the file
        u32 detach_values_of(void* module_base)
        {
            const std::scoped_lock lock(g_mutex);
            u32 count = 0;
            for (entry_t& entry : g_entries)
            {
                if (!entry.owned || entry.module_base != module_base) { continue; }
                entry.value.store(nullptr, std::memory_order_release);
                g_detached.push_back({module_base, std::move(entry.owned)});
                entry.owned = {};
                count++;
            }
            return count;
        }

        void release_values_of(void* module_base)
        {
            const std::scoped_lock lock(g_mutex);
            std::erase_if(g_detached, [module_base](const detached_t& d) { return d.module_base == module_base; });
        }

        const modules::unload_hook_registrar_t g_unload({"option value(s)", &detach_values_of, &release_values_of});
    } // namespace

    namespace detail
    {
        const void* get(u32 type_hash)
        {
            const u32 count = g_count.load(std::memory_order_acquire);
            for (u32 i = 0; i < count; i++)
            {
                if (g_entries[i].type_hash.load(std::memory_order_relaxed) != type_hash) { continue; }
                if (const void* value = g_entries[i].value.load(std::memory_order_acquire)) { return value; }
                break;
            }

            const std::scoped_lock lock(g_mutex);
            const reflection::type_t* type = type_of(type_hash);
            if (type) { return make(*type); }
            static bool warned = false;
            if (!warned && !reflection::all().empty())
            {
                warned = true;
                TAU_LOG_ERROR("OPTIONS", "A type read as options is not registered with options_type<T> in a "
                                         "TAU_REFLECT: its defaults");
            }
            return nullptr;
        }

        void set(u32 type_hash, const void* value)
        {
            if (!get(type_hash)) { return; }
            const std::scoped_lock lock(g_mutex);
            const reflection::type_t* type = type_of(type_hash);
            void* target = make(*type);
            const reflection::value_t defaults = value ? reflection::value_t{} : reflection::value_t(type);
            type->ops.assign(target, value ? value : defaults.data());
            clamp({type, target});
        }

        void shutdown()
        {
            const std::scoped_lock lock(g_mutex);
            for (entry_t& entry : g_entries)
            {
                entry.value.store(nullptr, std::memory_order_release);
                entry.owned = {};
            }
            g_detached.clear();
            g_doc = nlohmann::json::object();
        }
    } // namespace detail

    save::write_t save()
    {
        const std::scoped_lock lock(g_mutex);
        nlohmann::json doc = g_doc;
        if (g_graphics == graphics_e::FILE) { put(doc, GRAPHICS.key, GRAPHICS.save()); }
        for (const section_t& s : SECTIONS) { put(doc, s.key, s.save()); }
        for (entry_t& entry : g_entries)
        {
            const reflection::type_t* type = entry.owned ? type_of(entry.type_hash.load()) : nullptr;
            if (!type) { continue; }
            const reflection::value_t defaults(type);
            put(doc, type->key, reflection_json::diff({type, entry.owned.data()}, defaults.cref()));
        }
        // a failed write is tried again
        if (doc == g_doc && save::state(g_write) != save::write_state_e::FAILED) { return {}; }

        g_doc = std::move(doc);
        g_write =
            save::write_file(FILE_PATH, g_doc.dump(4, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
        return g_write;
    }

    void load(graphics_e graphics)
    {
        const std::scoped_lock lock(g_mutex);
        g_graphics = graphics;
        g_doc = nlohmann::json::object();
        g_write = {};
        if (const std::optional<std::string> text = save::read_file(FILE_PATH))
        {
            nlohmann::json doc = nlohmann::json::parse(*text, nullptr, false);
            if (!doc.is_object())
            {
                const std::optional<std::string> before = save::read_backup(FILE_PATH);
                doc = before ? nlohmann::json::parse(*before, nullptr, false) : nlohmann::json{};
                TAU_LOG_WARN("OPTIONS", "{} is not readable, {}", FILE_PATH,
                             doc.is_object() ? "its backup loaded" : "the defaults");
            }
            if (doc.is_object()) { g_doc = std::move(doc); }
        }

        if (graphics == graphics_e::FILE) { GRAPHICS.load(section(GRAPHICS.key)); }
        for (const section_t& s : SECTIONS) { s.load(section(s.key)); }
        for (entry_t& entry : g_entries)
        {
            const reflection::type_t* type = entry.owned ? type_of(entry.type_hash.load()) : nullptr;
            if (type) { type->ops.assign(entry.owned.data(), value_from_file(*type).data()); }
        }
    }
} // namespace tau::options
