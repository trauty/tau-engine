#pragma once

#include "entt/locator/locator.hpp"
#include "entt/meta/container.hpp"
#include "entt/meta/context.hpp"
#include "entt/meta/factory.hpp"
#include "entt/meta/meta.hpp"
#include "entt/meta/resolve.hpp"
#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/hash.h"
#include "tau/nameof.h"
#include "tau/systems/enabled.h"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tau { struct entity_ref_t; }

namespace tau::reflection
{
    using any_t = entt::meta_any;
    using type_t = entt::meta_type;
    using data_t = entt::meta_data;
    using custom_t = entt::meta_custom;
    using func_t = entt::meta_func;
    using ctx_t = entt::meta_ctx;

    template <typename T>
    using factory = entt::meta_factory<T>;

    using entt::forward_as_meta;
    using entt::resolve;

    using namespace entt::literals;

    // the component whether it is on or off (enabled_system)
    template <typename T>
    any_t get_component(tau::ecs::registry_t& reg, tau::ecs::entity_t entity)
    {
        if constexpr (std::is_empty_v<T>)
        {
            if (enabled_system::contains<T>(reg, entity)) { return any_t{std::in_place_type<T>}; }
        }
        else
        {
            if (T* component = enabled_system::find<T>(reg, entity))
            {
                return any_t{std::in_place_type<T&>, *component};
            }
        }
        return {};
    }

    // a new one goes off when its entity is off in the hierarchy, one already there resets in place
    template <typename T>
    void add_component(tau::ecs::registry_t& reg, tau::ecs::entity_t entity)
    {
        if constexpr (std::is_empty_v<T>) { enabled_system::add<T>(reg, entity); }
        else
        {
            T& component = enabled_system::add<T>(reg, entity);
            if constexpr (requires { component.on_added(); }) { component.on_added(); }
        }
    }

    template <typename T>
    void remove_component(tau::ecs::registry_t& reg, tau::ecs::entity_t entity)
    { enabled_system::remove<T>(reg, entity); }

    // a copy of value into the pool state names (always-on types: their own), moved from when move; none there yet
    template <typename T>
    void emplace_component(tau::ecs::registry_t& reg, tau::ecs::entity_t entity, enabled_system::state_e state,
                           void* value, bool move)
    {
        auto& pool =
            enabled_system::pool<T>(reg, enabled_system::always_enabled<T> ? enabled_system::state_e::ON : state);
        if constexpr (std::is_empty_v<T>) { pool.emplace(entity); }
        else
        {
            T& component = move ? pool.emplace(entity, std::move(*static_cast<T*>(value)))
                                : pool.emplace(entity, *static_cast<const T*>(value));
            if constexpr (requires { component.on_added(); }) { component.on_added(); }
        }
    }

    // a component type's calls, for code that knows it only by its reflection: plain calls, one table per type
    struct component_ops_t
    {
        // a reference to it, on or off; empty without one
        any_t (*get)(tau::ecs::registry_t&, tau::ecs::entity_t) = nullptr;
        void (*add)(tau::ecs::registry_t&, tau::ecs::entity_t) = nullptr;
        void (*remove)(tau::ecs::registry_t&, tau::ecs::entity_t) = nullptr;
        void (*emplace)(tau::ecs::registry_t&, tau::ecs::entity_t, enabled_system::state_e, void*, bool) = nullptr;
        enabled_system::state_e (*state)(const tau::ecs::registry_t&, tau::ecs::entity_t) = nullptr;
        void (*set_enabled)(tau::ecs::registry_t&, tau::ecs::entity_t, bool) = nullptr;
        void (*set_active)(tau::ecs::registry_t&, tau::ecs::entity_t, bool) = nullptr;
        bool always_enabled = false;
    };

    template <typename T>
    inline constexpr component_ops_t component_ops_of = {
        .get = &get_component<T>,
        .add = &add_component<T>,
        .remove = &remove_component<T>,
        .emplace = &emplace_component<T>,
        .state = &enabled_system::state_of<T>,
        .set_enabled = &enabled_system::set_enabled_now<T>,
        .set_active = &enabled_system::set_active<T>,
        .always_enabled = enabled_system::always_enabled<T>,
    };

    template <typename T>
    const component_ops_t* component_ops_table()
    { return &component_ops_of<T>; }

    enum class unit_e : u8_t
    {
        NONE,
        RADIANS,
    };

    enum class prop_flags_e : u8_t
    {
        NONE = 0,
        NOT_SAVED = 1 << 0,
        // a field or component the inspector leaves out
        HIDDEN = 1 << 1,
    };

    constexpr prop_flags_e operator|(prop_flags_e a, prop_flags_e b)
    { return static_cast<prop_flags_e>(static_cast<u8_t>(a) | static_cast<u8_t>(b)); }
    constexpr bool has_flag(prop_flags_e set, prop_flags_e flag)
    { return (static_cast<u8_t>(set) & static_cast<u8_t>(flag)) != 0; }

    struct editor_prop_t
    {
        const char* name = "Unknown";
        u64_t asset_type_hash = 0;
        // data_ref_t<T> fields: the data type's hash
        u32_t data_type = 0;
        unit_e unit = unit_e::NONE;
        prop_flags_e flags = prop_flags_e::NONE;

        bool is_list = false;
        // the inspector skips the field when false; gets the owning struct
        bool (*visible)(const void* instance) = nullptr;

        editor_prop_t() = default;
        editor_prop_t(const char* n) : name(n) {}
        editor_prop_t(const char* n, u64_t asset_type) : name(n), asset_type_hash(asset_type) {}
        editor_prop_t(const char* n, u64_t asset_type, bool list) : name(n), asset_type_hash(asset_type), is_list(list)
        {
        }
        editor_prop_t(const char* n, unit_e u) : name(n), unit(u) {}
    };

    struct stable_id
    {
        const char* name;
        constexpr explicit stable_id(const char* n) : name(n) {}
    };

    // asset_t<T> and std::vector<asset_t<T>> fields know their asset type
    template <typename F>
    struct asset_field_t
    {
        static constexpr u64_t type_id = 0;
        static constexpr bool is_list = false;
        static constexpr u32_t data_type = 0;
    };

    template <typename A>
    struct asset_field_t<asset_t<A>>
    {
        static constexpr u64_t type_id = get_type_id<A>();
        static constexpr bool is_list = false;
        static constexpr u32_t data_type = 0;
    };

    template <typename A>
    struct asset_field_t<std::vector<asset_t<A>>>
    {
        static constexpr u64_t type_id = get_type_id<A>();
        static constexpr bool is_list = true;
        static constexpr u32_t data_type = 0;
    };

    inline std::string meta_key(std::string_view name, u32_t id)
    { return name.empty() ? std::to_string(id) : std::string(name); }

    // asset_t<T> value as untyped handle, conversions per asset type
    inline asset_handle_t asset_of(const any_t& value)
    {
        const any_t untyped = value.allow_cast<asset_handle_t>();
        return untyped ? untyped.cast<asset_handle_t>() : asset_handle_t{};
    }

    inline std::vector<asset_handle_t> assets_of(const any_t& value)
    {
        const any_t untyped = value.allow_cast<std::vector<asset_handle_t>>();
        return untyped ? untyped.cast<std::vector<asset_handle_t>>() : std::vector<asset_handle_t>{};
    }

    template <typename P>
    struct member_type_t;

    template <typename C, typename M>
    struct member_type_t<M C::*>
    {
        using type = M;
    };

    template <typename F>
    constexpr bool is_entity_ref = std::is_same_v<F, entity_ref_t> || std::is_same_v<F, std::vector<entity_ref_t>>;

    template <auto MemberPtr>
    editor_prop_t field_prop(const char* label)
    {
        using field_t = asset_field_t<std::remove_cv_t<typename member_type_t<decltype(MemberPtr)>::type>>;
        if constexpr (field_t::type_id != 0)
        {
            editor_prop_t prop{label, field_t::type_id, field_t::is_list};
            prop.data_type = field_t::data_type;
            return prop;
        }
        else
        {
            return editor_prop_t{label};
        }
    }

    // the field builders shared by components and plain structs
    template <typename T, typename Self>
    class fields_t
    {
      public:
        fields_t(ctx_t& ctx, const char* label, prop_flags_e flags = prop_flags_e::NONE) : m_factory(ctx)
        {
            m_factory.type(tau::hash_string(tau::type_name<T>()), tau::type_label<T>.c_str())
                .template custom<editor_prop_t>(flagged(editor_prop_t{label}, flags));
        }

        template <auto MemberPtr>
        Self& field(const char* label, prop_flags_e flags = prop_flags_e::NONE)
        {
            return bind_field<MemberPtr>(tau::hash_string(tau::member_name<MemberPtr>()),
                                         tau::member_label<MemberPtr>.c_str(),
                                         flagged(field_prop<MemberPtr>(label), flags));
        }

        template <auto MemberPtr>
        Self& field(const char* label, stable_id id, prop_flags_e flags = prop_flags_e::NONE)
        {
            return bind_field<MemberPtr>(tau::hash_string(id.name), id.name,
                                         flagged(field_prop<MemberPtr>(label), flags));
        }

        template <auto Setter, auto Getter>
        Self& accessor(const char* label, stable_id id, prop_flags_e flags = prop_flags_e::NONE)
        {
            m_last = flagged(editor_prop_t{label}, flags);
            m_factory.template data<Setter, Getter>(tau::hash_string(id.name), id.name)
                .template custom<editor_prop_t>(m_last);
            return self();
        }

        template <auto Setter, auto Getter>
        Self& accessor(const char* label, unit_e unit, stable_id id, prop_flags_e flags = prop_flags_e::NONE)
        {
            m_last = flagged(editor_prop_t{label, unit}, flags);
            m_factory.template data<Setter, Getter>(tau::hash_string(id.name), id.name)
                .template custom<editor_prop_t>(m_last);
            return self();
        }

        // the field before is shown only while Fn(const T&) holds (fields of one light type, say)
        template <auto Fn>
        Self& visible_if()
        {
            m_last.visible = [](const void* instance) { return Fn(*static_cast<const T*>(instance)); };
            m_factory.template custom<editor_prop_t>(m_last);
            return self();
        }

        factory<T>& raw() { return m_factory; }

      protected:
        Self& self() { return static_cast<Self&>(*this); }

        static editor_prop_t flagged(editor_prop_t prop, prop_flags_e flags)
        {
            prop.flags = flags;
            return prop;
        }

        template <auto MemberPtr>
        Self& bind_field(u32_t id, const char* name, editor_prop_t prop)
        {
            using member_t = std::remove_cv_t<typename member_type_t<decltype(MemberPtr)>::type>;
            static_assert(!is_entity_ref<member_t>, "store ecs::entity_t, entity_ref_t holds a world pointer");
            if constexpr (requires { Self::NO_ENTITY_FIELDS; })
            {
                static_assert(!std::is_same_v<member_t, ecs::entity_t> &&
                                  !std::is_same_v<member_t, std::vector<ecs::entity_t>>,
                              "a data asset lives in no world, it cannot name an entity");
            }
            m_last = prop;
            m_factory.template data<MemberPtr>(id, name).template custom<editor_prop_t>(m_last);
            return self();
        }

        factory<T> m_factory;
        editor_prop_t m_last;
    };

    template <typename T>
    class component_t : public fields_t<T, component_t<T>>
    {
      public:
        // HIDDEN: not listed in the inspector nor its Add Component menu
        component_t(ctx_t& ctx, const char* label, prop_flags_e flags = prop_flags_e::NONE)
            : fields_t<T, component_t<T>>(ctx, label, flags)
        { this->m_factory.template func<&component_ops_table<T>>("ops"_h); }

        template <auto Fn>
        component_t& on_changed()
        {
            this->m_factory.template func<Fn>("on_changed"_h);
            return *this;
        }
    };

    // a plain struct for fields and list elements, not a component
    template <typename T>
    class structure_t : public fields_t<T, structure_t<T>>
    {
      public:
        using fields_t<T, structure_t<T>>::fields_t;
    };

    template <typename T>
    component_t<T> component(ctx_t& ctx, const char* label, prop_flags_e flags = prop_flags_e::NONE)
    { return component_t<T>{ctx, label, flags}; }

    // a component type's calls; null for a type that is not a component. A meta call: look it up once per type
    inline const component_ops_t* component_ops(const type_t& type)
    {
        const func_t fn = type ? type.func("ops"_h) : func_t{};
        return fn ? fn.invoke({}).cast<const component_ops_t*>() : nullptr;
    }

    template <typename T>
    structure_t<T> structure(ctx_t& ctx, const char* label)
    { return structure_t<T>{ctx, label}; }

    template <typename E>
    class enumeration_t
    {
      public:
        enumeration_t(ctx_t& ctx, const char* label) : m_factory(ctx)
        {
            m_factory.type(tau::hash_string(tau::type_name<E>()), tau::type_label<E>.c_str())
                .template custom<editor_prop_t>(label);
        }

        template <auto EnumValue>
        enumeration_t& value()
        {
            static_assert(!tau::enum_name<EnumValue>().empty(), "not an enumerator of this type");

            m_factory
                .template data<EnumValue>(tau::hash_string(tau::enum_name<EnumValue>()),
                                          tau::enum_label<EnumValue>.c_str())
                .template custom<editor_prop_t>(tau::enum_label<EnumValue>.c_str());
            return *this;
        }

        template <std::size_t Limit = 64>
        enumeration_t& discover()
        {
            discover_range(std::make_index_sequence<Limit>{});
            return *this;
        }

      private:
        template <std::size_t... Is>
        void discover_range(std::index_sequence<Is...>)
        { (try_value<static_cast<E>(Is)>(), ...); }

        template <auto EnumValue>
        void try_value()
        {
            if constexpr (!tau::enum_name<EnumValue>().empty()) { value<EnumValue>(); }
        }

        factory<E> m_factory;
    };

    template <typename E, std::size_t Limit = 64>
    enumeration_t<E> enumeration(ctx_t& ctx, const char* label)
    {
        enumeration_t<E> builder{ctx, label};
        builder.template discover<Limit>();
        return builder;
    }

    TAU_ENGINE_API std::optional<scene_value_type_e> pod_tag(const type_t& type);

    inline const void* value_data(const any_t& value) { return value.base().data(); }

    inline void* mutable_value_data(any_t& value)
    { return value.base().policy() == entt::any_policy::cref ? nullptr : const_cast<void*>(value.base().data()); }

    using register_func_t = void (*)(ctx_t&);

    TAU_ENGINE_API void add_registration(register_func_t fn);

    TAU_ENGINE_API void run_registrations(ctx_t& ctx);

    struct registrar_t
    {
        explicit registrar_t(register_func_t fn) { add_registration(fn); }
    };

    TAU_ENGINE_API void register_types();
    TAU_ENGINE_API void register_types_into(ctx_t& ctx);

    TAU_ENGINE_API void shutdown();

    inline ctx_t& get_engine_context() { return entt::locator<entt::meta_ctx>::value_or(); }
} // namespace tau::reflection

#define TAU_REFLECT_JOIN_INNER(a, b) a##b
#define TAU_REFLECT_JOIN(a, b) TAU_REFLECT_JOIN_INNER(a, b)

#define TAU_REFLECT() TAU_REFLECT_BLOCK(__COUNTER__)

#define TAU_REFLECT_BLOCK(id)                                                                                          \
    static void TAU_REFLECT_JOIN(tau_reflect_fn_, id)(::tau::reflection::ctx_t&);                                      \
    static const ::tau::reflection::registrar_t TAU_REFLECT_JOIN(tau_reflect_reg_,                                     \
                                                                 id){&TAU_REFLECT_JOIN(tau_reflect_fn_, id)};          \
    static void TAU_REFLECT_JOIN(tau_reflect_fn_, id)([[maybe_unused]] ::tau::reflection::ctx_t & ctx)
