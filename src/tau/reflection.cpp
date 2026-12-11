#include "reflection.h"

#include "tau/asset.h"
#include "tau/assets/import_settings.h"
#include "tau/color.h"
#include "tau/components/reflect.h"
#include "tau/ecs_fwd.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/reflection_visit.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <entt/entt.hpp>
#include <entt/meta/meta.hpp>
#include <limits>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace tau::reflection
{
    namespace
    {
        std::vector<register_func_t>& registrations()
        {
            static std::vector<register_func_t> list;
            return list;
        }
    } // namespace

    void add_registration(register_func_t fn)
    {
        if (fn != nullptr) { registrations().push_back(fn); }
    }

    namespace
    {
        // registrations that lost their key go here: nothing resolves from it
        ctx_t& discarded()
        {
            static ctx_t ctx;
            return ctx;
        }

        std::string_view name_of(const type_t& type) { return type.info().name(); }

        // a field's type, or a list's element (no prop)
        bool takes(const type_t& type, const field_meta_t* meta, std::string& why)
        {
            const value_class_t c = classify(type, meta);
            switch (c.kind)
            {
            case value_kind_e::UNSUPPORTED:
                why = type.is_class() ? "'" + std::string(name_of(type)) + "' has no structure<> registration"
                                      : "'" + std::string(name_of(type)) + "' is no reflected value type";
                return false;
            case value_kind_e::ENUM:
                if (type.data().begin() != type.data().end()) { return true; }
                why = "the enum '" + std::string(name_of(type)) + "' has no enumeration<> registration";
                return false;
            case value_kind_e::LIST: return takes(type.template_arg(0), nullptr, why);
            default: return true;
            }
        }

        // metadata the field's type has no use for: a range on a string, a colour on a float
        bool fits(const type_t& type, const field_meta_t& meta, std::string& why)
        {
            const std::optional<scene_value_type_e> tag = pod_tag(type);
            const pod_layout_t layout = tag ? pod_layout(*tag) : pod_layout_t{};
            const bool number = layout.scalar != scalar_e::NONE && layout.scalar != scalar_e::BOOL;
            if ((meta.has_min || meta.has_max || meta.step != 0.0 || meta.logarithmic) && !number)
            {
                why = "a range, step or log scale needs a number or a vector";
                return false;
            }
            if (meta.has_min && meta.has_max && !(meta.min <= meta.max))
            {
                why = "the range ends below its start";
                return false;
            }
            if (meta.color && !(tag == scene_value_type_e::VEC3 || tag == scene_value_type_e::VEC4 ||
                                tag == scene_value_type_e::COLOR))
            {
                why = "a colour needs a vec3 or vec4";
                return false;
            }
            return true;
        }

        // the value walkers leave such fields out at every save, snapshot and inspector frame: said once here
        void check_fields(ctx_t& ctx)
        {
            for (auto [id, type] : resolve(ctx))
            {
                if (type.is_enum() || type.name().empty()) { continue; }
                for (auto [field_id, data] : type.data())
                {
                    std::string why;
                    const field_meta_t* meta = meta_of(data);
                    if (meta && !fits(data.type(), *meta, why))
                    {
                        TAU_LOG_ERROR("REFLECTION", "{}::{}: {}, ignored by the editor", type.name(),
                                      meta_key(data.name(), field_id), why);
                    }
                    if (takes(data.type(), meta, why)) { continue; }
                    TAU_LOG_ERROR("REFLECTION", "{}::{} is not saved, snapshotted or edited: {}", type.name(),
                                  meta_key(data.name(), field_id), why);
                }
            }
        }

        // a bound as S, saturated to its range
        template <typename S>
        S bound(f64 value)
        {
            using limits = std::numeric_limits<S>;
            if constexpr (std::is_floating_point_v<S>) { return static_cast<S>(value); }
            else
            {
                if (!(value > static_cast<f64>(limits::lowest()))) { return limits::lowest(); }
                if (!(value < static_cast<f64>(limits::max()))) { return limits::max(); }
                return static_cast<S>(value);
            }
        }

        // NaN -> lo
        template <typename S>
        bool clamp_lanes(const field_meta_t& meta, void* data, u32_t count)
        {
            using limits = std::numeric_limits<S>;
            const S lo = meta.has_min ? bound<S>(meta.min) : limits::lowest();
            const S hi = meta.has_max ? bound<S>(meta.max) : limits::max();
            bool changed = false;
            for (u32_t i = 0; i < count; ++i)
            {
                S v;
                std::memcpy(&v, static_cast<char*>(data) + i * sizeof(S), sizeof(S));
                const S c = !(v >= lo) ? lo : !(v <= hi) ? hi : v;
                if (c == v) { continue; }
                std::memcpy(static_cast<char*>(data) + i * sizeof(S), &c, sizeof(S));
                changed = true;
            }
            return changed;
        }

        template <typename S>
        std::string lanes_text(const void* data, u32_t count)
        {
            std::string text = count > 1 ? "(" : "";
            for (u32_t i = 0; i < count; ++i)
            {
                S v;
                std::memcpy(&v, static_cast<const char*>(data) + i * sizeof(S), sizeof(S));
                text += (i ? ", " : "") + fmt::format("{}", v);
            }
            return count > 1 ? text + ")" : text;
        }

        std::string value_text(scene_value_type_e tag, const void* data)
        {
            const pod_layout_t layout = pod_layout(tag);
            switch (layout.scalar)
            {
            case scalar_e::NONE:
            case scalar_e::BOOL: return {};
            case scalar_e::I8: return lanes_text<i8_t>(data, layout.count);
            case scalar_e::U8: return lanes_text<u8_t>(data, layout.count);
            case scalar_e::I16: return lanes_text<i16_t>(data, layout.count);
            case scalar_e::U16: return lanes_text<u16_t>(data, layout.count);
            case scalar_e::I32: return lanes_text<i32_t>(data, layout.count);
            case scalar_e::U32: return lanes_text<u32_t>(data, layout.count);
            case scalar_e::I64: return lanes_text<i64_t>(data, layout.count);
            case scalar_e::U64: return lanes_text<u64_t>(data, layout.count);
            case scalar_e::F32: return lanes_text<f32>(data, layout.count);
            case scalar_e::F64: return lanes_text<f64>(data, layout.count);
            }
            return {};
        }

        bool clamp_struct(any_t& value, std::string& path, std::vector<clamped_field_t>& out)
        {
            const type_t type = value.type();
            bool changed = false;
            for (auto [id, data] : type.data())
            {
                const field_meta_t* meta = meta_of(data);
                const type_t field_type = data.type();
                const std::optional<scene_value_type_e> tag = pod_tag(field_type);
                const bool ranged = meta && (meta->has_min || meta->has_max) && tag;
                const bool nested = !tag && kind_of(field_type, meta) == value_kind_e::STRUCT;
                if (!ranged && !nested) { continue; }

                const std::size_t at = path.size();
                path += (at ? "." : "") + meta_key(data.name(), static_cast<u32_t>(id));
                any_t field = data.get(value);
                void* field_data = mutable_value_data(field);
                if (ranged && field_data)
                {
                    clamped_field_t& row = out.emplace_back();
                    row.path = path;
                    row.before = value_text(*tag, field_data);
                    row.changed = clamp_value(*meta, *tag, field_data);
                    row.after = row.changed ? value_text(*tag, field_data) : row.before;
                    if (row.changed) { changed = data.set(value, field) || changed; }
                }
                else if (nested && clamp_struct(field, path, out)) { changed = data.set(value, field) || changed; }
                path.resize(at);
            }
            return changed;
        }
    } // namespace

    ctx_t& registration_ctx(ctx_t& ctx, u32_t id, const entt::type_info& info, std::string_view key)
    {
        const type_t held = resolve(ctx, id);
        if (!held || held.info() == info) { return ctx; }
        TAU_LOG_ERROR("REFLECTION",
                      "'{}' has the key '{}' ({:08x}) of '{}': not registered. Rename it or move it into "
                      "a namespace of its own",
                      info.name(), key, id, held.info().name());
        return discarded();
    }

    bool field_id_taken(const type_t& owner, u32_t id, std::string_view name, bool bound_here)
    {
        const data_t held = owner ? owner.data(id) : data_t{};
        if (!held || (held.name() == name && !bound_here)) { return false; }
        TAU_LOG_ERROR("REFLECTION", "{}: the field '{}' has the id {:08x} of '{}': left out", owner.name(), name, id,
                      held.name());
        return true;
    }

    void meta_misuse(std::string_view type_key, std::string_view what)
    { TAU_LOG_ERROR("REFLECTION", "{}: .{}() before the first field: a field's metadata, ignored", type_key, what); }

    bool clamp_value(const field_meta_t& meta, scene_value_type_e tag, void* data)
    {
        if (!meta.has_min && !meta.has_max) { return false; }
        const pod_layout_t layout = pod_layout(tag);
        switch (layout.scalar)
        {
        case scalar_e::NONE:
        case scalar_e::BOOL: return false;
        case scalar_e::I8: return clamp_lanes<i8_t>(meta, data, layout.count);
        case scalar_e::U8: return clamp_lanes<u8_t>(meta, data, layout.count);
        case scalar_e::I16: return clamp_lanes<i16_t>(meta, data, layout.count);
        case scalar_e::U16: return clamp_lanes<u16_t>(meta, data, layout.count);
        case scalar_e::I32: return clamp_lanes<i32_t>(meta, data, layout.count);
        case scalar_e::U32: return clamp_lanes<u32_t>(meta, data, layout.count);
        case scalar_e::I64: return clamp_lanes<i64_t>(meta, data, layout.count);
        case scalar_e::U64: return clamp_lanes<u64_t>(meta, data, layout.count);
        case scalar_e::F32: return clamp_lanes<f32>(meta, data, layout.count);
        case scalar_e::F64: return clamp_lanes<f64>(meta, data, layout.count);
        }
        return false;
    }

    void clamp_fields(any_t& value, std::vector<clamped_field_t>& out)
    {
        std::string path;
        clamp_struct(value, path, out);
    }

    void run_registrations(ctx_t& ctx)
    {
        for (register_func_t fn : registrations()) { fn(ctx); }
        check_fields(ctx);
    }

    namespace
    {
        // the registrations a library's TAU_REFLECT blocks added
        u32_t remove_registrations_of(void* module_base)
        {
            return static_cast<u32_t>(
                std::erase_if(registrations(), [module_base](register_func_t fn)
                              { return os::module_base_of(reinterpret_cast<const void*>(fn)) == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload({"type registration(s)", &remove_registrations_of});

        struct key_alias_t
        {
            u32_t from_hash = 0;
            std::string to;
            u32_t to_hash = 0;
            void* module = nullptr;
        };

        // read by loads on job threads; empty for nearly every game, so a count skips the lock
        std::shared_mutex g_alias_mutex;
        std::vector<key_alias_t> g_aliases;
        std::atomic<u32_t> g_alias_count{0};

        u32_t remove_aliases_of(void* module_base)
        {
            std::unique_lock lock(g_alias_mutex);
            const auto removed = static_cast<u32_t>(
                std::erase_if(g_aliases, [module_base](const key_alias_t& a) { return a.module == module_base; }));
            g_alias_count.store(static_cast<u32_t>(g_aliases.size()), std::memory_order_release);
            return removed;
        }

        const modules::unload_hook_registrar_t g_unload_aliases({"type key alias(es)", &remove_aliases_of});

        // null: no type was renamed from it
        const key_alias_t* alias_of(u32_t from_hash)
        {
            const auto it = std::ranges::find(g_aliases, from_hash, &key_alias_t::from_hash);
            return it != g_aliases.end() ? &*it : nullptr;
        }
    } // namespace

    // never inlined: the return address names the registering module
    TAU_NOINLINE void add_key_alias(std::string_view from, std::string_view to)
    {
        void* module = modules::base_of(TAU_CALLER_ADDRESS());
        const u32_t from_hash = hash_string(from);
        std::unique_lock lock(g_alias_mutex);
        std::erase_if(g_aliases, [from_hash](const key_alias_t& a) { return a.from_hash == from_hash; });
        g_aliases.push_back({from_hash, std::string(to), hash_string(to), module});
        g_alias_count.store(static_cast<u32_t>(g_aliases.size()), std::memory_order_release);
    }

    u32_t current_key_hash(u32_t hash)
    {
        if (g_alias_count.load(std::memory_order_acquire) == 0) { return hash; }
        std::shared_lock lock(g_alias_mutex);
        const key_alias_t* alias = alias_of(hash);
        return alias ? alias->to_hash : hash;
    }

    std::optional<std::string> renamed_key(std::string_view key)
    {
        if (g_alias_count.load(std::memory_order_acquire) == 0) { return std::nullopt; }
        std::shared_lock lock(g_alias_mutex);
        const key_alias_t* alias = alias_of(hash_string(key));
        return alias ? std::optional<std::string>{alias->to} : std::nullopt;
    }

    namespace
    {
        struct migration_t
        {
            u32_t key_hash = 0;
            migrate_fn_t fn = nullptr;
            void* module = nullptr;
        };

        // read by loads on job threads
        std::shared_mutex g_migration_mutex;
        std::vector<migration_t> g_migrations;

        u32_t remove_migrations_of(void* module_base)
        {
            std::unique_lock lock(g_migration_mutex);
            return static_cast<u32_t>(
                std::erase_if(g_migrations, [module_base](const migration_t& m) { return m.module == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload_migrations({"saved data migration(s)", &remove_migrations_of});
    } // namespace

    // never inlined: the return address names the registering module
    TAU_NOINLINE void add_migration(std::string_view key, migrate_fn_t fn)
    {
        void* module = modules::base_of(TAU_CALLER_ADDRESS());
        const u32_t key_hash = hash_string(key);
        std::unique_lock lock(g_migration_mutex);
        std::erase_if(g_migrations, [key_hash](const migration_t& m) { return m.key_hash == key_hash; });
        g_migrations.push_back({key_hash, fn, module});
    }

    migrate_fn_t migration_of(std::string_view key)
    {
        const u32_t key_hash = hash_string(key);
        std::shared_lock lock(g_migration_mutex);
        const auto it = std::ranges::find(g_migrations, key_hash, &migration_t::key_hash);
        return it != g_migrations.end() ? it->fn : nullptr;
    }

    namespace
    {
        struct pod_entry_t
        {
            entt::id_type hash = 0;
            scene_value_type_e tag = scene_value_type_e::I32;
        };

        template <typename T, scene_value_type_e Tag>
        constexpr pod_entry_t pod_entry()
        {
            static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == pod_size(pod_layout(Tag)));
            return {entt::type_hash<T>::value(), Tag};
        }

        const std::array POD_TYPES = {
            pod_entry<bool, scene_value_type_e::BOOL>(), pod_entry<i8_t, scene_value_type_e::I8>(),
            pod_entry<u8_t, scene_value_type_e::U8>(),   pod_entry<i16_t, scene_value_type_e::I16>(),
            pod_entry<u16_t, scene_value_type_e::U16>(), pod_entry<i32, scene_value_type_e::I32>(),
            pod_entry<u32, scene_value_type_e::U32>(),   pod_entry<i64, scene_value_type_e::I64>(),
            pod_entry<i64_t, scene_value_type_e::I64>(), pod_entry<u64, scene_value_type_e::U64>(),
            pod_entry<u64_t, scene_value_type_e::U64>(), pod_entry<f32, scene_value_type_e::F32>(),
            pod_entry<f64, scene_value_type_e::F64>(),   pod_entry<vec2, scene_value_type_e::VEC2>(),
            pod_entry<vec3, scene_value_type_e::VEC3>(), pod_entry<vec4, scene_value_type_e::VEC4>(),
            pod_entry<quat, scene_value_type_e::QUAT>(), pod_entry<color_t, scene_value_type_e::COLOR>(),
        };
    } // namespace

    std::optional<scene_value_type_e> pod_tag(const type_t& type)
    {
        if (!type) { return std::nullopt; }

        const entt::id_type hash = type.info().hash();
        for (const pod_entry_t& entry : POD_TYPES)
        {
            if (entry.hash == hash) { return entry.tag; }
        }
        return std::nullopt;
    }

    void register_types() { register_types_into(get_engine_context()); }

    void register_types_into(ctx_t& ctx)
    {
        factory<std::string>(ctx).type("std::string"_h, "std::string");

        factory<i32>(ctx).type("i32"_h, "i32");
        factory<u32>(ctx).type("u32"_h, "u32");
        factory<bool>(ctx).type("bool"_h, "bool");

        factory<f32>(ctx).type("f32"_h, "f32");
        factory<asset_handle_t>(ctx).type("asset_handle_t"_h, "asset_handle_t");
        for (const asset_type_t& type : assets::types())
        {
            if (type.reflect) { type.reflect(ctx); }
        }

        factory<vec3>{ctx}.type("vec3"_h, "vec3").data<&vec3::x>("x"_h).data<&vec3::y>("y"_h).data<&vec3::z>("z"_h);

        reflect_transform(ctx);
        reflect_view_profile(ctx);
        reflect_camera(ctx);
        reflect_light(ctx);
        reflect_environment(ctx);
        reflect_decal(ctx);
        reflect_irradiance_volume(ctx);
        reflect_reflection_probe(ctx);
        reflect_fog_volume(ctx);
        reflect_physics(ctx);
        reflect_profile_volume(ctx);
        reflect_mesh_renderer(ctx);
        reflect_skinning(ctx);
        reflect_import_settings(ctx);
        reflect_graphics_settings(ctx);
    }

    void shutdown()
    {
        entt::meta_reset(get_engine_context());
        entt::meta_reset(discarded());
    }
} // namespace tau::reflection