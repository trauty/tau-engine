#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/hash.h"
#include "tau/math.h"
#include "tau/nameof.h"
#include "tau/scalar.h"
#include "tau/systems/enabled.h"

#include <algorithm>
#include <cstddef>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tau
{
    struct world_t;
    struct entity_ref_t;

    // shown after a value: shown = stored x display_scale
    struct unit_t
    {
        const char* symbol = "";
        f32 display_scale = 1.0f;
    };

    namespace units
    {
        inline constexpr unit_t NONE{};
        inline constexpr unit_t METRES{"m"};
        inline constexpr unit_t SECONDS{"s"};
        inline constexpr unit_t DEGREES{"deg"};
        // stored in radians, shown in degrees
        inline constexpr unit_t RADIANS{"deg", 57.2957795f};
        inline constexpr unit_t PIXELS{"px"};
        inline constexpr unit_t TEXELS{"texels"};
        inline constexpr unit_t PERCENT{"%"};
        inline constexpr unit_t KELVIN{"K"};
        inline constexpr unit_t EV{"EV"};
        inline constexpr unit_t LUX{"lx"};
        inline constexpr unit_t LUMENS{"lm"};
        inline constexpr unit_t NITS{"nits"};
        inline constexpr unit_t PER_METRE{"1/m"};
        inline constexpr unit_t PER_SECOND{"1/s"};
        inline constexpr unit_t HERTZ{"Hz"};
        inline constexpr unit_t DECIBELS{"dB"};
        inline constexpr unit_t METRES_PER_SECOND{"m/s"};
        inline constexpr unit_t NITS_PER_METRE{"nits/m"};
        inline constexpr unit_t KILOGRAMS{"kg"};
        inline constexpr unit_t MEGABYTES{"MB"};
    } // namespace units
} // namespace tau

// tau's own type descriptors: one registry, built whole by build() (hot reload builds it again), read without a lock
// between builds. Values are a type and a pointer (ref_t), nothing boxed
namespace tau::reflection
{
    enum class kind_e : u8
    {
        UNSUPPORTED,
        BOOL,
        I8,
        U8,
        I16,
        U16,
        I32,
        U32,
        I64,
        U64,
        F32,
        F64,
        VEC2,
        VEC3,
        VEC4,
        QUAT,
        STRING,
        ENTITY,
        ENUM,
        // asset_t<A>, data_ref_t<T>: an asset_handle_t
        ASSET,
        // a std::vector of those
        ASSET_LIST,
        LIST,
        STRUCT,
    };

    // a plain value's lanes; scalar NONE: not a plain value
    constexpr pod_layout_t layout_of(kind_e kind)
    {
        switch (kind)
        {
        case kind_e::BOOL: return {scalar_e::BOOL, 1};
        case kind_e::I8: return {scalar_e::I8, 1};
        case kind_e::U8: return {scalar_e::U8, 1};
        case kind_e::I16: return {scalar_e::I16, 1};
        case kind_e::U16: return {scalar_e::U16, 1};
        case kind_e::I32: return {scalar_e::I32, 1};
        case kind_e::U32: return {scalar_e::U32, 1};
        case kind_e::I64: return {scalar_e::I64, 1};
        case kind_e::U64: return {scalar_e::U64, 1};
        case kind_e::F32: return {scalar_e::F32, 1};
        case kind_e::F64: return {scalar_e::F64, 1};
        case kind_e::VEC2: return {scalar_e::F32, 2};
        case kind_e::VEC3: return {scalar_e::F32, 3};
        case kind_e::VEC4:
        case kind_e::QUAT: return {scalar_e::F32, 4};
        default: return {};
        }
    }

    constexpr bool is_pod(kind_e kind) { return layout_of(kind).scalar != scalar_e::NONE; }

    // numbers and vectors of them
    constexpr bool is_numeric(kind_e kind) { return is_pod(kind) && kind != kind_e::BOOL; }

    // a field below its parent's path, 0 is the root
    constexpr u32 path_hash(u32 parent, u32 field)
    {
        if (parent == 0) { return field; }
        u32 h = parent ^ 0x9e3779b9u;
        h = (h ^ field) * 0x01000193u;
        return h ^ (h >> 15);
    }

    // "shadows.distance_scale"
    constexpr u32 path_hash(std::string_view dotted)
    {
        u32 path = 0;
        size_t start = 0;
        while (start <= dotted.size())
        {
            const size_t dot = dotted.find('.', start);
            const size_t end = dot == std::string_view::npos ? dotted.size() : dot;
            path = path_hash(path, hash_string(dotted.substr(start, end - start)));
            if (dot == std::string_view::npos) { break; }
            start = dot + 1;
        }
        return path;
    }

    // attributes: small structs stored under their type's key hash, read as attr<range_t>(field)

    struct label_t
    { const char* text = ""; };

    struct tooltip_t
    { const char* text = nullptr; };

    // the name a field is saved under, when not its member's
    struct id_t
    { const char* name = ""; };

    // the inspector leaves it out
    struct hidden_t
    {
    };

    // a view of other fields: nothing saves it
    struct not_saved_t
    {
    };

    // the inspector shows it, nothing there edits it (runtime state: with not_saved)
    struct read_only_t
    {
    };

    // a vec3 / vec4 picked as a colour, HDR unless its range ends at 1
    struct color_t
    {
    };

    // drags by a share of the value, slides on a log scale
    struct logarithmic_t
    {
    };

    // a data type whose assets set only some fields: the inspector shows an override toggle per field
    struct partial_t
    {
    };

    // a setting of taste: a preset pick keeps the user's value
    struct preference_t
    {
    };

    // a slider, edits and settings clamped to it; loads keep what they read
    struct range_t
    {
        f64 lo = 0.0;
        f64 hi = 0.0;
    };

    // a drag that stops at lo, edits and settings clamped to it
    struct min_t
    { f64 lo = 0.0; };

    // a drag's change per pixel, 0: 0.01 (integers 1)
    struct step_t
    { f64 value = 0.0; };

    // the unit by the owning struct's value, over a unit_t
    struct unit_of_t
    { unit_t (*fn)(const void* owner) = nullptr; };

    // the inspector skips the field when false; gets the owning struct
    struct visible_if_t
    { bool (*fn)(const void* owner) = nullptr; };

    // an integer picked by name: name(value) for 0 .. count - 1, "" leaves a value out of the list. A string picked
    // from the names, none: what the list calls an empty one, null: it does not offer that
    struct choices_t
    {
        const char* (*name)(u32 value) = nullptr;
        u32 count = 0;
        const char* none = nullptr;
    };

    // an integer's bits by name: name(bit) for bits 0 .. count - 1, "" leaves a bit out
    struct flags_t
    {
        const char* (*name)(u32 bit) = nullptr;
        u32 count = 0;
    };

    // the space a point field is stored in
    enum class point_space_e : u8
    {
        // the entity's, scaled with it
        LOCAL,
        // from the entity's origin along its axes, not scaled with it
        LOCAL_UNSCALED,
        WORLD,
    };

    // a vec3 the editor drags in the scene view as a point of its entity
    struct point_t
    { point_space_e space = point_space_e::LOCAL; };

    // a type's editor icon: an entry of the editor's icon table, or a Phosphor glyph name; variant names a more
    // telling entry by a component's value (a light's kind), null: name
    struct icon_t
    {
        const char* name = "";
        const char* (*variant)(const void* value) = nullptr;
    };

    constexpr label_t label(const char* text) { return {text}; }
    constexpr tooltip_t tooltip(const char* text) { return {text}; }
    constexpr id_t id(const char* name) { return {name}; }
    constexpr range_t range(f64 lo, f64 hi) { return {lo, hi}; }
    constexpr min_t min(f64 lo) { return {lo}; }
    constexpr step_t step(f64 value) { return {value}; }
    constexpr choices_t choices(const char* (*name)(u32 value), u32 count, const char* none = nullptr)
    { return {name, count, none}; }
    constexpr flags_t flags(const char* (*name)(u32 bit), u32 count) { return {name, count}; }
    constexpr point_t point(point_space_e space) { return {space}; }
    constexpr icon_t icon(const char* name) { return {name}; }
    inline constexpr hidden_t hidden{};
    inline constexpr not_saved_t not_saved{};
    inline constexpr read_only_t read_only{};
    inline constexpr color_t color{};
    inline constexpr logarithmic_t logarithmic{};
    inline constexpr partial_t partial{};
    inline constexpr preference_t preference{};

    namespace detail
    {
        template <typename F>
        struct first_arg_t;
        template <typename R, typename A>
        struct first_arg_t<R (*)(A)>
        {
            using type = std::remove_cvref_t<A>;
        };

        template <auto Fn>
        unit_t unit_thunk(const void* owner)
        { return Fn(*static_cast<const typename first_arg_t<decltype(Fn)>::type*>(owner)); }

        template <auto Fn>
        bool visible_thunk(const void* owner)
        { return Fn(*static_cast<const typename first_arg_t<decltype(Fn)>::type*>(owner)); }

        template <auto Fn>
        const char* icon_thunk(const void* value)
        { return Fn(*static_cast<const typename first_arg_t<decltype(Fn)>::type*>(value)); }
    } // namespace detail

    // name, or the entry const char* Fn(const T&) picks by the value (null: name)
    template <auto Fn>
    constexpr icon_t icon(const char* name)
    { return {name, &detail::icon_thunk<Fn>}; }

    // unit_t Fn(const T&) of the owning T
    template <auto Fn>
    inline constexpr unit_of_t unit_of{&detail::unit_thunk<Fn>};

    // shown only while bool Fn(const T&) holds (fields of one light type, say)
    template <auto Fn>
    inline constexpr visible_if_t visible_if{&detail::visible_thunk<Fn>};

    // an attribute's key: its type's
    template <typename A>
    constexpr u32 attr_key()
    { return hash_string(type_key<A>()); }

    struct attr_t
    {
        u32 key = 0;
        const void* value = nullptr;
    };

    // which fields of a partial struct are set (structure_t::partial), by their place in type_t::fields. Only those are
    // saved, a load sets what it reads; the others are for the reader to fill in from elsewhere (a base, a parent)
    struct set_fields_t
    {
        static constexpr u32 LIMIT = 64;
        u64 bits = 0;

        constexpr bool has(u32 index) const { return (bits >> index & 1u) != 0; }
        constexpr void add(u32 index) { bits |= u64(1) << index; }
        constexpr void remove(u32 index) { bits &= ~(u64(1) << index); }
        constexpr bool any() const { return bits != 0; }
        bool operator==(const set_fields_t&) const = default;
    };

    struct type_t;

    struct value_ops_t
    {
        void (*construct)(void* at) = nullptr;
        void (*destroy)(void* at) = nullptr;
        void (*copy)(void* at, const void* from) = nullptr;
        void (*move)(void* at, void* from) = nullptr;
        void (*assign)(void* to, const void* from) = nullptr;
    };

    // std::vector<E>
    struct list_ops_t
    {
        u32 (*size)(const void* list) = nullptr;
        void* (*data)(void* list) = nullptr;
        void (*resize)(void* list, u32 count) = nullptr;
        // a copy of value at index, null: a default one
        void (*insert)(void* list, u32 index, const void* value) = nullptr;
        void (*erase)(void* list, u32 index) = nullptr;
    };

    // a component type's calls, for code that knows it only by its reflection
    struct component_ops_t
    {
        // the component on or off; null without one (an empty type: a stand-in nothing writes)
        void* (*get)(ecs::registry_t&, ecs::entity_t) = nullptr;
        // a new one goes off when its entity is off in the hierarchy, one already there resets in place
        void (*add)(ecs::registry_t&, ecs::entity_t) = nullptr;
        void (*remove)(ecs::registry_t&, ecs::entity_t) = nullptr;
        // one value per entity, stride bytes apart, into the pool state names (always-on types: their own); copies,
        // moved from when move; none there yet
        void (*emplace)(ecs::registry_t&, std::span<const ecs::entity_t>, enabled_system::state_e, void* values,
                        u32 stride, bool move) = nullptr;
        enabled_system::state_e (*state)(const ecs::registry_t&, ecs::entity_t) = nullptr;
        void (*set_enabled)(ecs::registry_t&, ecs::entity_t, bool) = nullptr;
        void (*set_active)(ecs::registry_t&, ecs::entity_t, bool) = nullptr;
        // after a load, an undo or an inspector edit set its fields
        void (*on_changed)(world_t&, ecs::entity_t) = nullptr;
        // its pool's id (enabled_system::pool_id)
        u32 storage = 0;
        bool always_enabled = false;
    };

    struct enumerator_t
    {
        u32 id = 0;
        std::string_view name;
        const char* label = "";
        const char* tooltip = nullptr;
        i64 value = 0;
    };

    struct field_t
    {
        u32 id = 0;
        // within the owner; accessor fields have none
        u32 offset = 0;
        const type_t* type = nullptr;
        std::string_view name;
        const char* label = "";
        // cached from the attributes
        bool hidden = false;
        bool not_saved = false;
        bool read_only = false;
        bool color = false;
        bool logarithmic = false;
        std::vector<attr_t> attrs;
        // accessor fields: value is a constructed value of type
        void (*get)(const void* object, void* value) = nullptr;
        void (*set)(void* object, const void* value) = nullptr;

        bool accessor() const { return get != nullptr; }
        std::string key() const { return std::string(name); }
    };

    // a value inside a struct, flattened through its nested structs (not through lists or accessors)
    struct leaf_t
    {
        const field_t* field = nullptr;
        // from the outer struct; an accessor's is its owner's
        u32 offset = 0;
        // path_hash of the field ids down to it
        u32 path = 0;
        // itself or a struct above
        bool not_saved = false;
    };

    struct type_t
    {
        u32 hash = 0;
        std::string_view key;
        const char* label = "";
        u32 size = 0;
        u32 align = 0;
        kind_e kind = kind_e::UNSUPPORTED;
        // structs, components, enums and data types registered, not only named by a field
        bool defined = false;
        // copyable as bytes
        bool trivial = false;
        // a value of it holds one somewhere (lists and nested structs included)
        bool holds_entities = false;
        bool holds_assets = false;
        bool holds_strings = false;
        // cached from the attributes
        bool hidden = false;
        // data_type<T>: data assets hold it
        bool data_asset = false;
        value_ops_t ops;
        // in declaration order
        std::vector<field_t> fields;
        // STRUCT: every leaf below the fields, in declaration order
        std::vector<leaf_t> leaves;
        // partial structs: where a value keeps its set_fields_t
        static constexpr u32 NOT_PARTIAL = UINT32_MAX;
        u32 set_offset = NOT_PARTIAL;
        // ENUM: read through the underlying type
        std::vector<enumerator_t> enumerators;
        u8 underlying_size = 0;
        bool underlying_signed = false;
        // LIST / ASSET_LIST
        const type_t* element = nullptr;
        list_ops_t list;
        // ASSET / ASSET_LIST: the asset type, a data_ref_t's data type
        u64 asset_type = 0;
        u32 data_type = 0;
        // null: not a component
        const component_ops_t* component = nullptr;
        std::vector<attr_t> attrs;

        const field_t* field(u32 id) const
        {
            for (const field_t& f : fields)
            {
                if (f.id == id) { return &f; }
            }
            return nullptr;
        }

        // of a value of it; null: not a partial struct, every field counts
        set_fields_t* set_fields(void* value) const
        {
            return set_offset != NOT_PARTIAL ? reinterpret_cast<set_fields_t*>(static_cast<u8*>(value) + set_offset)
                                             : nullptr;
        }
        const set_fields_t* set_fields(const void* value) const { return set_fields(const_cast<void*>(value)); }
        u32 index_of(const field_t& field) const { return static_cast<u32>(&field - fields.data()); }

        const enumerator_t* enumerator_of(u32 id) const
        {
            for (const enumerator_t& e : enumerators)
            {
                if (e.id == id) { return &e; }
            }
            return nullptr;
        }

        const enumerator_t* enumerator_by_value(i64 value) const
        {
            for (const enumerator_t& e : enumerators)
            {
                if (e.value == value) { return &e; }
            }
            return nullptr;
        }
    };

    // a value walker takes it: no unsupported type, no struct never registered, no list of one
    inline bool walkable(const type_t& type)
    {
        switch (type.kind)
        {
        case kind_e::UNSUPPORTED: return false;
        case kind_e::STRUCT: return type.defined;
        case kind_e::LIST:
        case kind_e::ASSET_LIST: return type.element && walkable(*type.element);
        default: return true;
        }
    }

    template <typename A>
    const A* attr(std::span<const attr_t> attrs)
    {
        constexpr u32 key = attr_key<A>();
        for (const attr_t& a : attrs)
        {
            if (a.key == key) { return static_cast<const A*>(a.value); }
        }
        return nullptr;
    }

    template <typename A>
    const A* attr(const field_t& field)
    { return attr<A>(field.attrs); }

    template <typename A>
    const A* attr(const type_t& type)
    { return attr<A>(type.attrs); }

    inline const char* tooltip_of(const field_t& field)
    {
        const tooltip_t* t = attr<tooltip_t>(field);
        return t ? t->text : nullptr;
    }

    inline const char* tooltip_of(const type_t& type)
    {
        const tooltip_t* t = attr<tooltip_t>(type);
        return t ? t->text : nullptr;
    }

    // the type's icon entry, its variant for value when it has one; null without the attribute
    inline const char* icon_of(const type_t& type, const void* value = nullptr)
    {
        const icon_t* i = attr<icon_t>(type);
        if (!i) { return nullptr; }
        if (i->variant && value)
        {
            if (const char* variant = i->variant(value)) { return variant; }
        }
        return i->name;
    }

    // the field's unit for the owning struct's value
    inline unit_t unit_of_field(const field_t& field, const void* owner)
    {
        if (const unit_of_t* u = attr<unit_of_t>(field); u && owner) { return u->fn(owner); }
        const unit_t* u = attr<unit_t>(field);
        return u ? *u : unit_t{};
    }

    inline bool visible(const field_t& field, const void* owner)
    {
        const visible_if_t* v = attr<visible_if_t>(field);
        return !v || !owner || v->fn(owner);
    }

    inline i64 enum_value(const type_t& type, const void* data)
    {
        switch (type.underlying_size)
        {
        case 1: return type.underlying_signed ? *static_cast<const i8*>(data) : *static_cast<const u8*>(data);
        case 2: return type.underlying_signed ? *static_cast<const i16*>(data) : *static_cast<const u16*>(data);
        case 4: return type.underlying_signed ? *static_cast<const i32*>(data) : *static_cast<const u32*>(data);
        default: return *static_cast<const i64*>(data);
        }
    }

    inline void set_enum_value(const type_t& type, void* data, i64 value)
    {
        switch (type.underlying_size)
        {
        case 1: *static_cast<u8*>(data) = static_cast<u8>(value); return;
        case 2: *static_cast<u16*>(data) = static_cast<u16>(value); return;
        case 4: *static_cast<u32*>(data) = static_cast<u32>(value); return;
        default: *static_cast<i64*>(data) = value; return;
        }
    }

    // the registry being built: registration functions add to it
    struct types_t;

    TAU_ENGINE_API const type_t* find(u32 hash);
    // every type registered, in registration order (builtins first)
    TAU_ENGINE_API std::span<const type_t* const> all();
    // new with every build: what keeps type pointers checks it
    TAU_ENGINE_API u32 generation();
    // what saved data is read by: each type's key, kind and fields (id, type, saved or not), enumerators, aliases, the
    // keys with a migration (not what it does) and moved fields; builds with the same hash find the same unknown keys
    TAU_ENGINE_API u64 keys_hash();

    namespace detail
    {
        template <typename F>
        constexpr bool is_char = std::is_same_v<F, char> || std::is_same_v<F, wchar_t> || std::is_same_v<F, char8_t> ||
                                 std::is_same_v<F, char16_t> || std::is_same_v<F, char32_t>;

        template <typename F>
        struct is_vector_t : std::false_type
        {
        };
        template <typename E, typename A>
        struct is_vector_t<std::vector<E, A>> : std::true_type
        {
            using element = E;
        };
    } // namespace detail

    // asset_t<A> and data_ref_t<T> (assets/data.h): a handle, saved as an asset reference
    template <typename F>
    struct asset_traits_t
    {
        static constexpr bool is_asset = false;
    };

    template <typename A>
    struct asset_traits_t<asset_t<A>>
    {
        static constexpr bool is_asset = true;
        static constexpr u64 asset_type = get_type_id<A>();
        static constexpr u32 data_type = 0;
        static std::string key() { return "asset_t<" + std::string(type_key<A>()) + ">"; }
    };

    template <typename F>
    constexpr kind_e kind_of()
    {
        using enum kind_e;
        if constexpr (std::is_same_v<F, bool>) { return BOOL; }
        else if constexpr (std::is_integral_v<F> && !detail::is_char<F>)
        {
            constexpr bool s = std::is_signed_v<F>;
            if constexpr (sizeof(F) == 1) { return s ? I8 : U8; }
            else if constexpr (sizeof(F) == 2) { return s ? I16 : U16; }
            else if constexpr (sizeof(F) == 4) { return s ? I32 : U32; }
            else if constexpr (sizeof(F) == 8) { return s ? I64 : U64; }
            else
            {
                return UNSUPPORTED;
            }
        }
        else if constexpr (std::is_same_v<F, f32>) { return F32; }
        else if constexpr (std::is_same_v<F, f64>) { return F64; }
        else if constexpr (std::is_same_v<F, vec2>) { return VEC2; }
        else if constexpr (std::is_same_v<F, vec3>) { return VEC3; }
        else if constexpr (std::is_same_v<F, vec4>) { return VEC4; }
        else if constexpr (std::is_same_v<F, quat>) { return QUAT; }
        else if constexpr (std::is_same_v<F, std::string>) { return STRING; }
        else if constexpr (std::is_same_v<F, ecs::entity_t>) { return ENTITY; }
        else if constexpr (std::is_enum_v<F>) { return ENUM; }
        else if constexpr (asset_traits_t<F>::is_asset) { return ASSET; }
        else if constexpr (detail::is_vector_t<F>::value)
        {
            using E = typename detail::is_vector_t<F>::element;
            if constexpr (std::is_same_v<E, bool>) { return UNSUPPORTED; }
            else if constexpr (kind_of<E>() == UNSUPPORTED) { return UNSUPPORTED; }
            else if constexpr (asset_traits_t<E>::is_asset) { return ASSET_LIST; }
            else
            {
                return LIST;
            }
        }
        else if constexpr (std::is_class_v<F>)
        {
            // shapes no value walker takes: other containers, views, optionals, variants, smart pointers, pairs,
            // callables
            constexpr bool unsupported =
                requires { typename F::key_type; } || requires { typename F::element_type; } ||
                requires { typename F::first_type; } || requires(const F& f) { f.has_value(); } ||
                requires(const F& f) { f.valueless_by_exception(); } || requires { &F::operator(); } ||
                (requires { typename F::value_type; } && requires(const F& f) { f.size(); });
            return unsupported ? UNSUPPORTED : STRUCT;
        }
        else
        {
            return UNSUPPORTED;
        }
    }

    // what saves a field of F: a number (no char), bool, enum, std::string, vec / quat, asset_t, data_ref_t,
    // ecs::entity_t, a struct (registered with structure<> before the build ends) or a std::vector of these
    template <typename F>
    concept reflectable_field = kind_of<F>() != kind_e::UNSUPPORTED;

    namespace detail
    {
        template <typename F>
        constexpr std::string_view builtin_key()
        {
            using enum kind_e;
            switch (kind_of<F>())
            {
            case BOOL: return "bool";
            case I8: return "i8";
            case U8: return "u8";
            case I16: return "i16";
            case U16: return "u16";
            case I32: return "i32";
            case U32: return "u32";
            case I64: return "i64";
            case U64: return "u64";
            case F32: return "f32";
            case F64: return "f64";
            case VEC2: return "vec2";
            case VEC3: return "vec3";
            case VEC4: return "vec4";
            case QUAT: return "quat";
            case STRING: return "std::string";
            case ENTITY: return "entity";
            default: return {};
            }
        }

        template <typename F>
        constexpr bool named = kind_of<F>() == kind_e::STRUCT || kind_of<F>() == kind_e::ENUM;

        template <typename F>
        std::string key_text()
        {
            if constexpr (named<F>) { return std::string(type_key<F>()); }
            else if constexpr (asset_traits_t<F>::is_asset) { return asset_traits_t<F>::key(); }
            else if constexpr (is_vector_t<F>::value)
            {
                return "std::vector<" + key_text<typename is_vector_t<F>::element>() + ">";
            }
            else
            {
                return std::string(builtin_key<F>());
            }
        }
    } // namespace detail

    // the id of a reflected type: its key's hash (scene components, data assets, enums)
    template <typename T>
    constexpr u32 type_hash()
    { return hash_string(type_key<T>()); }

    // any reflected F's key hash, generic ones (lists, asset handles) included
    template <typename F>
    u32 key_hash()
    {
        if constexpr (detail::named<F>) { return type_hash<F>(); }
        else if constexpr (!detail::builtin_key<F>().empty()) { return hash_string(detail::builtin_key<F>()); }
        else
        {
            static const u32 hash = hash_string(detail::key_text<F>());
            return hash;
        }
    }

    // null: not registered
    template <typename T>
    const type_t* type_of()
    { return find(key_hash<T>()); }

    struct cref_t
    {
        const type_t* type = nullptr;
        const void* data = nullptr;

        explicit operator bool() const { return type != nullptr && data != nullptr; }

        template <typename T>
        const T* as() const
        { return type && type->hash == key_hash<T>() ? static_cast<const T*>(data) : nullptr; }

        // not an accessor field's
        cref_t field(const field_t& f) const { return {f.type, static_cast<const u8*>(data) + f.offset}; }
    };

    struct ref_t
    {
        const type_t* type = nullptr;
        void* data = nullptr;

        explicit operator bool() const { return type != nullptr && data != nullptr; }
        operator cref_t() const { return {type, data}; }

        template <typename T>
        T* as() const
        { return type && type->hash == key_hash<T>() ? static_cast<T*>(data) : nullptr; }

        ref_t field(const field_t& f) const { return {f.type, static_cast<u8*>(data) + f.offset}; }
    };

    // a type null when T is not registered
    template <typename T>
    ref_t ref_of(T& value)
    { return {type_of<T>(), &value}; }

    template <typename T>
    cref_t cref_of(const T& value)
    { return {type_of<T>(), &value}; }

    // what makes and frees values of a type, copied from it: owned values outlive a build of the types (a cache
    // dropped when a game library closes, after the types went)
    struct value_layout_t
    {
        value_ops_t ops;
        u32 size = 0;
        u32 align = 1;
        bool trivial = false;

        static value_layout_t of(const type_t* type)
        {
            return type ? value_layout_t{type->ops, type->size, std::max<u32>(type->align, 1), type->trivial}
                        : value_layout_t{};
        }
    };

    // one owned value of a reflected type, made and freed through its ops; type() only while its build lives
    class TAU_ENGINE_API value_t
    {
      public:
        value_t() = default;
        // a default value
        explicit value_t(const type_t* type);
        // a copy of from
        value_t(const type_t* type, const void* from);
        value_t(const value_t& other);
        value_t(value_t&& other) noexcept;
        value_t& operator=(const value_t& other);
        value_t& operator=(value_t&& other) noexcept;
        ~value_t();

        template <typename T>
        static value_t of(const T& value)
        { return value_t(type_of<T>(), &value); }

        explicit operator bool() const { return m_data != nullptr; }
        const type_t* type() const { return m_type; }
        void* data() { return m_data; }
        const void* data() const { return m_data; }
        ref_t ref() { return {m_type, m_data}; }
        cref_t cref() const { return {m_type, m_data}; }

        template <typename T>
        T* as()
        { return ref().as<T>(); }

        template <typename T>
        const T* as() const
        { return cref().as<T>(); }

      private:
        void reset();

        const type_t* m_type = nullptr;
        value_layout_t m_layout;
        void* m_data = nullptr;
    };

    // owned values of one type, contiguous; type() only while its build lives
    class TAU_ENGINE_API column_t
    {
      public:
        column_t() = default;
        explicit column_t(const type_t* type);
        column_t(const column_t&) = delete;
        column_t& operator=(const column_t&) = delete;
        column_t(column_t&& other) noexcept;
        column_t& operator=(column_t&& other) noexcept;
        ~column_t();

        // a default value at the end
        void* push();
        // a copy of from at the end
        void* push(const void* from);
        void pop();
        void reserve(u32 count);

        const type_t* type() const { return m_type; }
        u32 size() const { return m_count; }
        // bytes from one value to the next
        u32 stride() const { return m_stride; }
        void* at(u32 index) { return m_bytes + static_cast<size_t>(index) * m_stride; }
        const void* at(u32 index) const { return m_bytes + static_cast<size_t>(index) * m_stride; }

      private:
        void release();

        const type_t* m_type = nullptr;
        value_layout_t m_layout;
        u8* m_bytes = nullptr;
        u32 m_count = 0;
        u32 m_capacity = 0;
        u32 m_stride = 0;
    };

    // a field moved into a nested struct (fields grouped): its old flat key read into the group's field; group null:
    // the field is gone, its saved value dropped without the unknown-field warning
    struct field_move_t
    {
        const char* from;
        const char* group = nullptr;
        const char* to = nullptr;
    };

    struct stored_move_t
    {
        u32 from_hash = 0;
        // empty: the field is gone
        std::string_view group;
        std::string_view to;
    };

    // the key a saved one names now: itself unless a type was renamed from it
    TAU_ENGINE_API u32 current_key_hash(u32 hash);
    TAU_ENGINE_API std::optional<std::string> renamed_key(std::string_view key);

    // a component's saved fields of an earlier shape, fixed as a scene or prefab is read (component_t::migrate): own
    // and components are nlohmann::json (the type's saved fields, the entity's or override part's components)
    using migrate_fn_t = bool (*)(void* own, void* components);
    // null: the key has none
    TAU_ENGINE_API migrate_fn_t migration_of(std::string_view key);

    // the type's moved fields by its key hash, empty: none
    TAU_ENGINE_API std::span<const stored_move_t> field_moves(u32 type_hash);

    namespace detail
    {
        struct type_desc_t
        {
            u32 hash = 0;
            std::string key;
            // the C++ name, telling apart types that share a key
            std::string_view qualified;
            const char* label = "";
            u32 size = 0;
            u32 align = 0;
            kind_e kind = kind_e::UNSUPPORTED;
            bool trivial = false;
            value_ops_t ops;
            std::span<const enumerator_t> enumerators;
            u8 underlying_size = 0;
            bool underlying_signed = false;
            const type_t* element = nullptr;
            list_ops_t list;
            u64 asset_type = 0;
            u32 data_type = 0;
        };

        struct field_desc_t
        {
            std::string_view name;
            // null: the name as a title
            const char* label = nullptr;
            u32 offset = 0;
            const type_t* type = nullptr;
            void (*get)(const void* object, void* value) = nullptr;
            void (*set)(void* object, const void* value) = nullptr;
        };

        struct attr_arg_t
        {
            u32 key = 0;
            const void* value = nullptr;
            u32 size = 0;
            u32 align = 0;
        };

        // found by its hash or added; the same key of another C++ type: logged, a type nothing reads
        TAU_ENGINE_API type_t* declare(types_t& types, const type_desc_t& desc);
        // registered by its builder: the first one only (logged), false for the others
        TAU_ENGINE_API bool define(types_t& types, type_t* type);
        TAU_ENGINE_API void add_type_attrs(types_t& types, type_t* type, std::span<const attr_arg_t> attrs);
        TAU_ENGINE_API void add_field(types_t& types, type_t* owner, const field_desc_t& desc,
                                      std::span<const attr_arg_t> attrs);
        TAU_ENGINE_API void set_component(types_t& types, type_t* type, const component_ops_t& ops);
        TAU_ENGINE_API void set_on_changed(type_t* type, void (*fn)(world_t&, ecs::entity_t));
        TAU_ENGINE_API void set_data_asset(type_t* type);
        TAU_ENGINE_API void set_partial(type_t* type, u32 set_offset);
        TAU_ENGINE_API void set_enumerator(types_t& types, type_t* type, u32 id, std::span<const attr_arg_t> attrs);
        TAU_ENGINE_API void add_alias(types_t& types, std::string_view from, std::string_view to);
        TAU_ENGINE_API void add_migration(types_t& types, std::string_view key, migrate_fn_t fn);
        TAU_ENGINE_API void add_field_moves(types_t& types, u32 type_hash, std::span<const field_move_t> moves);
        // a runtime label for a runtime name ("local_euler" -> "Local Euler"), kept with the types
        TAU_ENGINE_API const char* title_of(types_t& types, std::string_view name);

        template <typename A>
        attr_arg_t attr_arg(const A& value)
        {
            static_assert(std::is_trivially_copyable_v<A>, "an attribute is a small struct of numbers, strings and "
                                                           "function pointers");
            return {attr_key<A>(), &value, static_cast<u32>(sizeof(A)), static_cast<u32>(alignof(A))};
        }

        // what a field attribute needs of the field's type
        template <typename A, typename F>
        constexpr bool attr_fits()
        {
            constexpr kind_e kind = kind_of<F>();
            if constexpr (std::is_same_v<A, range_t> || std::is_same_v<A, min_t> || std::is_same_v<A, step_t> ||
                          std::is_same_v<A, logarithmic_t> || std::is_same_v<A, unit_t> || std::is_same_v<A, unit_of_t>)
            {
                return is_numeric(kind);
            }
            else if constexpr (std::is_same_v<A, color_t>) { return kind == kind_e::VEC3 || kind == kind_e::VEC4; }
            else if constexpr (std::is_same_v<A, point_t>) { return kind == kind_e::VEC3; }
            else if constexpr (std::is_same_v<A, partial_t> || std::is_same_v<A, icon_t>) { return false; }
            else
            {
                return true;
            }
        }

        template <typename A>
        constexpr bool type_attr_fits()
        {
            return !(std::is_same_v<A, range_t> || std::is_same_v<A, min_t> || std::is_same_v<A, step_t> ||
                     std::is_same_v<A, logarithmic_t> || std::is_same_v<A, unit_t> || std::is_same_v<A, unit_of_t> ||
                     std::is_same_v<A, color_t> || std::is_same_v<A, not_saved_t> || std::is_same_v<A, id_t> ||
                     std::is_same_v<A, visible_if_t> || std::is_same_v<A, point_t> || std::is_same_v<A, read_only_t>);
        }

        template <typename T>
        constexpr value_ops_t value_ops_of()
        {
            static_assert(std::is_default_constructible_v<T> && std::is_copy_constructible_v<T>,
                          "a reflected type is default constructible and copyable");
            return {
                .construct = [](void* at) { new (at) T(); },
                .destroy = [](void* at) { static_cast<T*>(at)->~T(); },
                .copy = [](void* at, const void* from) { new (at) T(*static_cast<const T*>(from)); },
                .move = [](void* at, void* from) { new (at) T(std::move(*static_cast<T*>(from))); },
                .assign = [](void* to, const void* from) { *static_cast<T*>(to) = *static_cast<const T*>(from); },
            };
        }

        template <typename E>
        constexpr list_ops_t list_ops_of()
        {
            using list_t = std::vector<E>;
            return {
                .size = [](const void* list) { return static_cast<u32>(static_cast<const list_t*>(list)->size()); },
                .data = [](void* list) -> void* { return static_cast<list_t*>(list)->data(); },
                .resize = [](void* list, u32 count) { static_cast<list_t*>(list)->resize(count); },
                .insert =
                    [](void* list, u32 index, const void* value)
                {
                    list_t& l = *static_cast<list_t*>(list);
                    l.insert(l.begin() + index, value ? *static_cast<const E*>(value) : E{});
                },
                .erase =
                    [](void* list, u32 index)
                {
                    list_t& l = *static_cast<list_t*>(list);
                    l.erase(l.begin() + index);
                },
            };
        }

        template <typename T>
        void* get_component(ecs::registry_t& reg, ecs::entity_t entity)
        {
            if constexpr (std::is_empty_v<T>)
            {
                static T stand_in{};
                return enabled_system::contains<T>(reg, entity) ? &stand_in : nullptr;
            }
            else
            {
                return enabled_system::find<T>(reg, entity);
            }
        }

        template <typename T>
        void add_component(ecs::registry_t& reg, ecs::entity_t entity)
        {
            if constexpr (std::is_empty_v<T>) { enabled_system::add<T>(reg, entity); }
            else
            {
                T& component = enabled_system::add<T>(reg, entity);
                if constexpr (requires { component.on_added(); }) { component.on_added(); }
            }
        }

        template <typename T>
        void remove_component(ecs::registry_t& reg, ecs::entity_t entity)
        { enabled_system::remove<T>(reg, entity); }

        template <typename T>
        void emplace_component(ecs::registry_t& reg, std::span<const ecs::entity_t> entities,
                               enabled_system::state_e state, void* values, u32 stride, bool move)
        {
            auto& pool =
                enabled_system::pool<T>(reg, enabled_system::always_enabled<T> ? enabled_system::state_e::ON : state);
            if constexpr (std::is_empty_v<T>)
            {
                for (const ecs::entity_t entity : entities) { pool.emplace(entity); }
            }
            else
            {
                u8* at = static_cast<u8*>(values);
                for (const ecs::entity_t entity : entities)
                {
                    T& value = *reinterpret_cast<T*>(at);
                    T& component = move ? pool.emplace(entity, std::move(value)) : pool.emplace(entity, value);
                    if constexpr (requires { component.on_added(); }) { component.on_added(); }
                    at += stride;
                }
            }
        }

        template <typename T>
        component_ops_t component_ops_of()
        {
            return {
                .get = &get_component<T>,
                .add = &add_component<T>,
                .remove = &remove_component<T>,
                .emplace = &emplace_component<T>,
                .state = &enabled_system::state_of<T>,
                .set_enabled = &enabled_system::set_enabled_now<T>,
                .set_active = &enabled_system::set_active<T>,
                .on_changed = nullptr,
                .storage = enabled_system::type_hash<T>(),
                .always_enabled = enabled_system::always_enabled<T>,
            };
        }

        constexpr u32 ENUM_LIMIT = 64;

        template <auto V>
        void try_enumerator(std::vector<enumerator_t>& out)
        {
            if constexpr (!enum_name<V>().empty())
            {
                out.push_back({
                    .id = hash_string(enum_name<V>()),
                    .name = enum_name<V>(),
                    .label = enum_label<V>.c_str(),
                    .tooltip = nullptr,
                    .value = static_cast<i64>(V),
                });
            }
        }

        template <typename E, size_t... Is>
        void discover(std::vector<enumerator_t>& out, std::index_sequence<Is...>)
        { (try_enumerator<static_cast<E>(Is)>(out), ...); }

        template <typename F>
        type_t* declare_type(types_t& types);

        template <typename F>
        type_desc_t desc_of(types_t& types)
        {
            constexpr kind_e kind = kind_of<F>();
            type_desc_t d;
            d.key = key_text<F>();
            d.hash = key_hash<F>();
            d.qualified = nameof_detail::qualified_name<F>();
            d.size = static_cast<u32>(sizeof(F));
            d.align = static_cast<u32>(alignof(F));
            d.kind = kind;
            d.trivial = std::is_trivially_copyable_v<F>;
            d.ops = value_ops_of<F>();
            if constexpr (named<F>) { d.label = type_title<F>.c_str(); }
            if constexpr (kind == kind_e::ASSET)
            {
                static_assert(sizeof(F) == sizeof(asset_handle_t) && alignof(F) == alignof(asset_handle_t),
                              "an asset field has the untyped handle's layout");
                d.asset_type = asset_traits_t<F>::asset_type;
                d.data_type = asset_traits_t<F>::data_type;
            }
            if constexpr (kind == kind_e::LIST || kind == kind_e::ASSET_LIST)
            {
                using E = typename is_vector_t<F>::element;
                d.element = declare_type<E>(types);
                d.list = list_ops_of<E>();
                if constexpr (kind == kind_e::ASSET_LIST)
                {
                    d.asset_type = asset_traits_t<E>::asset_type;
                    d.data_type = asset_traits_t<E>::data_type;
                }
            }
            if constexpr (kind == kind_e::ENUM)
            {
                using U = std::underlying_type_t<F>;
                d.underlying_size = static_cast<u8>(sizeof(U));
                d.underlying_signed = std::is_signed_v<U>;
            }
            return d;
        }

        // a field's type: added at its first use; a struct waits for its structure<> (or component<>) registration,
        // an enum takes its enumerators now
        template <typename F>
        type_t* declare_type(types_t& types)
        {
            type_desc_t d = desc_of<F>(types);
            if constexpr (kind_of<F>() == kind_e::ENUM)
            {
                std::vector<enumerator_t> values;
                discover<F>(values, std::make_index_sequence<ENUM_LIMIT>{});
                d.enumerators = values;
                type_t* type = declare(types, d);
                define(types, type);
                return type;
            }
            else
            {
                return declare(types, d);
            }
        }

        template <typename P>
        struct member_t;

        template <typename C, typename M>
        struct member_t<M C::*>
        {
            using owner = C;
            using type = std::remove_cv_t<M>;
        };

        template <auto M>
        u32 offset_of()
        {
            using owner = typename member_t<decltype(M)>::owner;
            // storage for one, never constructed: only member addresses are taken
            union probe_t
            {
                probe_t() {}
                ~probe_t() {}
                owner object;
            } probe;
            return static_cast<u32>(reinterpret_cast<const unsigned char*>(&(probe.object.*M)) -
                                    reinterpret_cast<const unsigned char*>(&probe.object));
        }

        template <typename F>
        constexpr bool is_entity_ref = std::is_same_v<F, entity_ref_t> || std::is_same_v<F, std::vector<entity_ref_t>>;

        template <typename A>
        constexpr bool is_id = std::is_same_v<A, id_t>;

        inline const char* id_name(const id_t& a, const char*) { return a.name; }
        template <typename A>
        const char* id_name(const A&, const char* earlier)
        { return earlier; }

        inline const char* label_text(const label_t& a, const char*) { return a.text; }
        template <typename A>
        const char* label_text(const A&, const char* earlier)
        { return earlier; }

        template <typename... A>
        const char* id_of(const A&... attrs)
        {
            const char* name = nullptr;
            ((name = id_name(attrs, name)), ...);
            return name;
        }

        template <typename... A>
        const char* label_of(const A&... attrs)
        {
            const char* text = nullptr;
            ((text = label_text(attrs, text)), ...);
            return text;
        }

        template <typename F, bool NoEntities, typename... A>
        void check_field()
        {
            static_assert(!is_entity_ref<F>, "store ecs::entity_t, entity_ref_t holds a world pointer");
            static_assert(reflectable_field<F>,
                          "no value walker takes this field's type: a number (no char), bool, enum, std::string, "
                          "vec / quat, asset_t, data_ref_t, ecs::entity_t, a registered struct or a std::vector of "
                          "these");
            static_assert(!NoEntities ||
                              (!std::is_same_v<F, ecs::entity_t> && !std::is_same_v<F, std::vector<ecs::entity_t>>),
                          "a data asset, a save and options live in no world, they cannot name an entity");
            static_assert((attr_fits<A, F>() && ...),
                          "an attribute the field's type has no use for: a range, min, step, log scale or unit needs a "
                          "number or a vector, a colour a vec3 or vec4, a point a vec3; partial and icon are a type's");
        }

        template <auto M, bool NoEntities, typename... A>
        void add_member(types_t& types, type_t* owner, const A&... attrs)
        {
            using F = typename member_t<decltype(M)>::type;
            check_field<F, NoEntities, A...>();
            const char* id_name = id_of(attrs...);
            const char* text = label_of(attrs...);
            const attr_arg_t args[] = {attr_arg_t{}, attr_arg(attrs)...};
            add_field(types, owner,
                      {
                          .name = id_name ? std::string_view(id_name) : member_name<M>(),
                          .label = text ? text : member_title<M>.c_str(),
                          .offset = offset_of<M>(),
                          .type = declare_type<F>(types),
                      },
                      std::span<const attr_arg_t>(args).subspan(1));
        }

        template <typename G>
        struct getter_t;
        template <typename R, typename T>
        struct getter_t<R (*)(const T&)>
        {
            using owner = T;
            using value = std::remove_cvref_t<R>;
        };

        // Set: void(T&, const V&), Get: V(const T&)
        template <auto Set, auto Get, bool NoEntities, typename... A>
        void add_accessor(types_t& types, type_t* owner, const A&... attrs)
        {
            using T = typename getter_t<decltype(Get)>::owner;
            using F = typename getter_t<decltype(Get)>::value;
            check_field<F, NoEntities, A...>();
            static_assert((is_id<A> || ...), "an accessor needs its saved name: id(\"...\")");
            const char* id_name = id_of(attrs...);
            const char* text = label_of(attrs...);
            const attr_arg_t args[] = {attr_arg_t{}, attr_arg(attrs)...};
            add_field(types, owner,
                      {
                          .name = id_name,
                          .label = text,
                          .offset = 0,
                          .type = declare_type<F>(types),
                          .get = [](const void* object, void* value)
                          { *static_cast<F*>(value) = Get(*static_cast<const T*>(object)); },
                          .set = [](void* object, const void* value)
                          { Set(*static_cast<T*>(object), *static_cast<const F*>(value)); },
                      },
                      std::span<const attr_arg_t>(args).subspan(1));
        }

        // a struct registered by its builder; null when another registration holds its key
        template <typename T, typename... A>
        type_t* define_struct(types_t& types, const A&... attrs)
        {
            static_assert(kind_of<T>() == kind_e::STRUCT, "a struct or class type, not a container");
            static_assert((type_attr_fits<A>() && ...), "a field's attribute given to a type");
            type_t* type = declare_type<T>(types);
            if (!define(types, type)) { return nullptr; }
            const attr_arg_t args[] = {attr_arg_t{}, attr_arg(attrs)...};
            add_type_attrs(types, type, std::span<const attr_arg_t>(args).subspan(1));
            return type;
        }

        template <auto Fn>
        void on_changed_thunk(world_t& world, ecs::entity_t entity)
        { Fn(world, entity); }

        template <typename F>
        struct json_of;
        template <typename J>
        struct json_of<bool (*)(J&, J&)>
        {
            using type = J;
        };

        template <auto Fn>
        bool migrate_thunk(void* own, void* components)
        {
            using json_t = typename json_of<decltype(Fn)>::type;
            return Fn(*static_cast<json_t*>(own), *static_cast<json_t*>(components));
        }
    } // namespace detail

    template <typename T>
    class component_t
    {
      public:
        component_t(types_t& types, type_t* type) : m_types(&types), m_type(type) {}

        template <auto M, typename... A>
        component_t& field(const A&... attrs)
        {
            if (m_type) { detail::add_member<M, false>(*m_types, m_type, attrs...); }
            return *this;
        }

        template <auto Set, auto Get, typename... A>
        component_t& accessor(const A&... attrs)
        {
            if (m_type) { detail::add_accessor<Set, Get, false>(*m_types, m_type, attrs...); }
            return *this;
        }

        // void Fn(world_t&, ecs::entity_t)
        template <auto Fn>
        component_t& on_changed()
        {
            if (m_type) { detail::set_on_changed(m_type, &detail::on_changed_thunk<Fn>); }
            return *this;
        }

        // saved under old_key before: loads as this type, saves as its own key
        component_t& renamed_from(const char* old_key)
        {
            if (m_type) { detail::add_alias(*m_types, old_key, type_key<T>()); }
            return *this;
        }

        // a saved field that moved out of the type (into another component): bool Fn(nlohmann::json& own,
        // nlohmann::json& components) moves it in the tagged JSON as read (after renamed_from), true when it changed
        // anything; entities and instance overrides alike
        template <auto Fn>
        component_t& migrate()
        {
            if (m_type) { detail::add_migration(*m_types, type_key<T>(), &detail::migrate_thunk<Fn>); }
            return *this;
        }

        // fields grouped or gone since older saves: they migrate as scenes and prefabs load
        component_t& moved_fields(std::span<const field_move_t> moves)
        {
            if (m_type) { detail::add_field_moves(*m_types, type_hash<T>(), moves); }
            return *this;
        }

      private:
        types_t* m_types;
        type_t* m_type;
    };

    // a plain struct for fields and list elements, not a component
    template <typename T>
    class structure_t
    {
      public:
        structure_t(types_t& types, type_t* type) : m_types(&types), m_type(type) {}

        template <auto M, typename... A>
        structure_t& field(const A&... attrs)
        {
            if (m_type) { detail::add_member<M, false>(*m_types, m_type, attrs...); }
            return *this;
        }

        template <auto Set, auto Get, typename... A>
        structure_t& accessor(const A&... attrs)
        {
            if (m_type) { detail::add_accessor<Set, Get, false>(*m_types, m_type, attrs...); }
            return *this;
        }

        // each value knows which of its fields are set, in the set_fields_t member S: for list elements and nested
        // structs of data assets and saves (a component's own fields are always all there). The inspector marks and
        // resets them
        template <auto S>
        structure_t& partial()
        {
            static_assert(std::is_same_v<typename detail::member_t<decltype(S)>::type, set_fields_t>);
            if (m_type) { detail::set_partial(m_type, detail::offset_of<S>()); }
            return *this;
        }

        structure_t& moved_fields(std::span<const field_move_t> moves)
        {
            if (m_type) { detail::add_field_moves(*m_types, type_hash<T>(), moves); }
            return *this;
        }

      private:
        types_t* m_types;
        type_t* m_type;
    };

    // a struct that lives in no world (a data asset, a save, options): fields as for structure<T>, none names an entity
    template <typename T>
    class record_t
    {
      public:
        record_t(types_t& types, type_t* type) : m_types(&types), m_type(type) {}

        template <auto M, typename... A>
        record_t& field(const A&... attrs)
        {
            if (m_type) { detail::add_member<M, true>(*m_types, m_type, attrs...); }
            return *this;
        }

        // saved as old_key before: loads as this type, saves as its own key
        record_t& renamed_from(const char* old_key)
        {
            if (m_type) { detail::add_alias(*m_types, old_key, type_key<T>()); }
            return *this;
        }

        record_t& moved_fields(std::span<const field_move_t> moves)
        {
            if (m_type) { detail::add_field_moves(*m_types, type_hash<T>(), moves); }
            return *this;
        }

      private:
        types_t* m_types;
        type_t* m_type;
    };

    template <typename E>
    class enumeration_t
    {
      public:
        enumeration_t(types_t& types, type_t* type) : m_types(&types), m_type(type) {}

        // an enumerator's label or tooltip (the inspector's list)
        template <auto V, typename... A>
        enumeration_t& value(const A&... attrs)
        {
            static_assert(std::is_same_v<decltype(V), E> && !enum_name<V>().empty(), "not an enumerator of this type");
            static_assert(((std::is_same_v<A, label_t> || std::is_same_v<A, tooltip_t>) && ...),
                          "an enumerator takes a label or a tooltip");
            const detail::attr_arg_t args[] = {detail::attr_arg_t{}, detail::attr_arg(attrs)...};
            detail::set_enumerator(*m_types, m_type, hash_string(enum_name<V>()),
                                   std::span<const detail::attr_arg_t>(args).subspan(1));
            return *this;
        }

      private:
        types_t* m_types;
        type_t* m_type;
    };

    // a component: fields saved in scenes and prefabs, edited in the inspector, on / off by enabled_system
    template <typename T, typename... A>
    component_t<T> component(types_t& types, const A&... attrs)
    {
        type_t* type = detail::define_struct<T>(types, attrs...);
        if (type) { detail::set_component(types, type, detail::component_ops_of<T>()); }
        return {types, type};
    }

    template <typename T, typename... A>
    structure_t<T> structure(types_t& types, const A&... attrs)
    { return {types, detail::define_struct<T>(types, attrs...)}; }

    // an enum registers itself at a field's first use: this adds a label or tooltips
    template <typename E, typename... A>
    enumeration_t<E> enumeration(types_t& types, const A&... attrs)
    {
        static_assert(std::is_enum_v<E>);
        static_assert(((std::is_same_v<A, label_t> || std::is_same_v<A, tooltip_t>) && ...),
                      "an enum takes a label or a tooltip");
        type_t* type = detail::declare_type<E>(types);
        const detail::attr_arg_t args[] = {detail::attr_arg_t{}, detail::attr_arg(attrs)...};
        detail::add_type_attrs(types, type, std::span<const detail::attr_arg_t>(args).subspan(1));
        return {types, type};
    }

    // a field's bounds from its range or min
    struct bounds_t
    {
        bool has_min = false;
        bool has_max = false;
        f64 min = 0.0;
        f64 max = 0.0;
    };

    inline bounds_t bounds_of(const field_t& field)
    {
        if (const range_t* r = attr<range_t>(field)) { return {true, true, r->lo, r->hi}; }
        if (const min_t* m = attr<min_t>(field)) { return {true, false, m->lo, 0.0}; }
        return {};
    }

    // how a value of this field is edited
    enum class widget_e : u8
    {
        NONE,
        CHECKBOX,
        DRAG,
        SLIDER,
        COLOR,
        // a list of names (choices)
        CHOICE,
        // a checkbox per named bit (flags)
        FLAGS,
    };

    inline widget_e widget_of(const field_t* field, kind_e kind)
    {
        if (!is_pod(kind)) { return widget_e::NONE; }
        if (kind == kind_e::BOOL) { return widget_e::CHECKBOX; }
        const bool vector = kind == kind_e::VEC3 || kind == kind_e::VEC4;
        if (field && field->color && vector) { return widget_e::COLOR; }
        const bool integer =
            is_numeric(kind) && kind != kind_e::F32 && kind != kind_e::F64 && layout_of(kind).count == 1;
        if (field && integer && attr<choices_t>(*field)) { return widget_e::CHOICE; }
        if (field && integer && attr<flags_t>(*field)) { return widget_e::FLAGS; }
        const bounds_t b = field ? bounds_of(*field) : bounds_t{};
        if (b.has_min && b.has_max) { return widget_e::SLIDER; }
        return widget_e::DRAG;
    }

    // a field's value (kind: its pod kind) within its bounds, a NaN at the low bound; false: it was already
    TAU_ENGINE_API bool clamp_value(const field_t& field, kind_e kind, void* data);

    // a ranged field clamp_fields visited: its path (outer.inner), the value before and after as text
    struct clamped_field_t
    {
        std::string path;
        std::string before;
        std::string after;
        bool changed = false;
    };

    // every ranged field of a struct value, nested structs included, clamped; each one visited is reported
    TAU_ENGINE_API void clamp_fields(ref_t value, std::vector<clamped_field_t>& out);

    using register_func_t = void (*)(types_t&);

    TAU_ENGINE_API void add_registration(register_func_t fn);

    struct registrar_t
    {
        explicit registrar_t(register_func_t fn) { add_registration(fn); }
    };

    // the engine's types and every registration added (game libraries' TAU_REFLECT blocks), the old types dropped;
    // logs what no value walker takes. Nothing may hold a type pointer across it (generation())
    TAU_ENGINE_API void build();

    TAU_ENGINE_API void shutdown();
} // namespace tau::reflection

#define TAU_REFLECT_JOIN_INNER(a, b) a##b
#define TAU_REFLECT_JOIN(a, b) TAU_REFLECT_JOIN_INNER(a, b)

// at namespace scope outside any namespace: the body is a member of tau::reflection, so its names need no prefix
// (component<T>(types, tooltip("...")).field<&T::x>(min(0.0), units::METRES))
#define TAU_REFLECT() TAU_REFLECT_BLOCK(TAU_REFLECT_JOIN(tau_reflect_fn_, __COUNTER__))

#define TAU_REFLECT_BLOCK(fn)                                                                                          \
    namespace tau::reflection::registered { static void fn(::tau::reflection::types_t&); }                             \
    static const ::tau::reflection::registrar_t TAU_REFLECT_JOIN(fn, _registrar){&::tau::reflection::registered::fn};  \
    void tau::reflection::registered::fn([[maybe_unused]] ::tau::reflection::types_t& types)
