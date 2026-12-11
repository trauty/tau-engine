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
#include <entt/entt.hpp>
#include <entt/meta/meta.hpp>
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
        bool takes(const type_t& type, const editor_prop_t* prop, std::string& why)
        {
            const value_class_t c = classify(type, prop);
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

        // the value walkers leave such fields out at every save, snapshot and inspector frame: said once here
        void check_fields(ctx_t& ctx)
        {
            for (auto [id, type] : resolve(ctx))
            {
                if (type.is_enum() || type.name().empty()) { continue; }
                for (auto [field_id, data] : type.data())
                {
                    std::string why;
                    if (takes(data.type(), prop_of(data), why)) { continue; }
                    TAU_LOG_ERROR("REFLECTION", "{}::{} is not saved, snapshotted or edited: {}", type.name(),
                                  meta_key(data.name(), field_id), why);
                }
            }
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