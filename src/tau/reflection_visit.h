#pragma once

#include "tau/reflection.h"

#include <span>
#include <string>
#include <utility>
#include <vector>

// one classification and one recursion for reflected values: what writes a value out is a visitor (tagged JSON, the
// snapshot, settings JSON, asset roots, entity refs), what reads one in is a source (scene properties, the snapshot,
// settings JSON); each is a small struct beside its format, no rule repeated
namespace tau::reflection
{
    enum class value_kind_e : u8_t
    {
        UNSUPPORTED,
        POD,
        STRING,
        ENTITY,
        ENUM,
        // fields only, by their meta: a list element has none
        ASSET,
        ASSET_LIST,
        LIST,
        STRUCT,
    };

    inline const field_meta_t* meta_of(const data_t& data) { return static_cast<const field_meta_t*>(data.custom()); }

    inline bool is_saved(const field_meta_t* meta) { return meta == nullptr || !meta->not_saved; }

    struct value_class_t
    {
        value_kind_e kind = value_kind_e::UNSUPPORTED;
        // POD: its tag
        scene_value_type_e pod = scene_value_type_e::I32;
    };

    // asset fields by their meta, then by type; an entity before enums (entt's entity is one)
    inline value_class_t classify(const type_t& type, const field_meta_t* meta)
    {
        using enum value_kind_e;
        if (meta != nullptr && meta->asset_type_hash != 0) { return {meta->is_list ? ASSET_LIST : ASSET}; }
        if (!type) { return {}; }
        if (const std::optional<scene_value_type_e> tag = pod_tag(type)) { return {POD, *tag}; }

        const entt::id_type hash = type.info().hash();
        if (hash == entt::type_hash<std::string>::value()) { return {STRING}; }
        if (hash == entt::type_hash<ecs::entity_t>::value()) { return {ENTITY}; }
        if (type.is_enum()) { return {ENUM}; }
        if (type.is_sequence_container()) { return {LIST}; }
        if (type.data().begin() != type.data().end()) { return {STRUCT}; }
        return {};
    }

    inline value_kind_e kind_of(const type_t& type, const field_meta_t* meta) { return classify(type, meta).kind; }

    // a field holding a registered struct
    inline bool is_struct(const data_t& data) { return kind_of(data.type(), meta_of(data)) == value_kind_e::STRUCT; }

    struct field_t
    {
        u32_t id = 0;
        data_t data;
        type_t type;
        const field_meta_t* meta = nullptr;
        value_class_t value;

        // its name, else its id as text
        std::string key() const { return meta_key(data.name(), id); }
    };

    inline field_t field_of(u32_t id, const data_t& data)
    {
        const field_meta_t* meta = meta_of(data);
        const type_t type = data.type();
        return {id, data, type, meta, classify(type, meta)};
    }

    // visit: a value out to a visitor V. Every call is optional:
    //   static constexpr bool ALL_FIELDS     NOT_SAVED fields too (asset roots, entity refs); else saved ones only
    //   bool pod(scene_value_type_e, const void* bytes)   bool string(const std::string&)   bool entity(ecs::entity_t)
    //   bool enumeration(const type_t&, i32)   bool asset(const field_meta_t&, asset_handle_t)
    //   bool asset_list(const field_meta_t&, std::span<const asset_handle_t>)   bool unsupported(const type_t&)
    //   bool begin_list(const type_t& element, size_t count)   void end_element()   void end_list(bool ok)
    //   void begin_struct(const type_t&)   void end_struct()   void begin_fields(const type_t&)   void end_fields()
    //   bool begin_field(const field_t&) (false: skipped)   void end_field(const field_t&, bool ok)
    //   bool done()                          a search stops at what it looked for
    // a false: the value did not encode; a list fails with its first element, a field is left out
    namespace visit_detail
    {
        template <typename V>
        constexpr bool all_fields()
        {
            if constexpr (requires { V::ALL_FIELDS; }) { return V::ALL_FIELDS; }
            else
            {
                return false;
            }
        }

        template <typename V>
        bool done(V& v)
        {
            if constexpr (requires { v.done(); }) { return v.done(); }
            else
            {
                return false;
            }
        }

        template <typename V>
        bool unsupported(const type_t& type, V& v)
        {
            if constexpr (requires { v.unsupported(type); }) { return v.unsupported(type); }
            else
            {
                return false;
            }
        }
    } // namespace visit_detail

    template <typename V>
    void visit_fields(const type_t& type, any_t& instance, V& v);

    template <typename V>
    bool visit_value(const type_t& type, const field_meta_t* meta, value_class_t c, any_t& value, V& v)
    {
        switch (c.kind)
        {
        case value_kind_e::POD:
            if constexpr (requires { v.pod(scene_value_type_e{}, static_cast<const void*>(nullptr)); })
            {
                const void* bytes = value_data(value);
                return bytes != nullptr && v.pod(c.pod, bytes);
            }
            return true;
        case value_kind_e::STRING:
            if constexpr (requires { v.string(std::string{}); }) { return v.string(value.cast<const std::string&>()); }
            return true;
        case value_kind_e::ENTITY:
            if constexpr (requires { v.entity(ecs::entity_t{}); }) { return v.entity(value.cast<ecs::entity_t>()); }
            return true;
        case value_kind_e::ENUM:
            if constexpr (requires { v.enumeration(type, i32{}); })
            {
                const any_t as_int = std::as_const(value).allow_cast<i32>();
                if (!as_int) { return visit_detail::unsupported(type, v); }
                return v.enumeration(type, as_int.cast<i32>());
            }
            return true;
        case value_kind_e::ASSET:
            if constexpr (requires { v.asset(*meta, asset_handle_t{}); }) { return v.asset(*meta, asset_of(value)); }
            return true;
        case value_kind_e::ASSET_LIST:
            if constexpr (requires { v.asset_list(*meta, std::span<const asset_handle_t>{}); })
            {
                const std::vector<asset_handle_t> handles = assets_of(value);
                return v.asset_list(*meta, std::span<const asset_handle_t>{handles});
            }
            return true;
        case value_kind_e::LIST:
        {
            auto list = value.as_sequence_container();
            const type_t element_type = list.value_type();
            const value_class_t element_class = classify(element_type, nullptr);
            if constexpr (requires { v.begin_list(element_type, std::size_t{}); })
            {
                if (!v.begin_list(element_type, list.size())) { return false; }
            }

            bool ok = true;
            for (any_t element : list)
            {
                if (!visit_value(element_type, nullptr, element_class, element, v))
                {
                    ok = false;
                    break;
                }
                if constexpr (requires { v.end_element(); }) { v.end_element(); }
                if (visit_detail::done(v)) { break; }
            }
            if constexpr (requires { v.end_list(ok); }) { v.end_list(ok); }
            return ok;
        }
        case value_kind_e::STRUCT:
            if constexpr (requires { v.begin_struct(type); }) { v.begin_struct(type); }
            visit_fields(type, value, v);
            if constexpr (requires { v.end_struct(); }) { v.end_struct(); }
            return true;
        case value_kind_e::UNSUPPORTED: break;
        }
        return visit_detail::unsupported(type, v);
    }

    namespace visit_detail
    {
        template <typename V>
        bool visit_field(const field_t& field, any_t& instance, V& v)
        {
            if constexpr (requires { v.begin_field(field); })
            {
                if (!v.begin_field(field)) { return !done(v); }
            }
            any_t value = field.data.get(instance);
            const bool ok = visit_value(field.type, field.meta, field.value, value, v);
            if constexpr (requires { v.end_field(field, ok); }) { v.end_field(field, ok); }
            return !done(v);
        }
    } // namespace visit_detail

    // a type's fields classified once, for many values of it (a pool's components); all: NOT_SAVED ones too
    inline std::vector<field_t> fields_of(const type_t& type, bool all)
    {
        std::vector<field_t> fields;
        for (auto [id, data] : type.data())
        {
            if (all || is_saved(meta_of(data))) { fields.push_back(field_of(static_cast<u32_t>(id), data)); }
        }
        return fields;
    }

    // the ones visitor V walks
    template <typename V>
    std::vector<field_t> fields_for(const type_t& type)
    { return fields_of(type, visit_detail::all_fields<V>()); }

    // a struct's (or a component's) fields in reflection order
    template <typename V>
    void visit_fields(const type_t& type, any_t& instance, V& v)
    {
        if constexpr (requires { v.begin_fields(type); }) { v.begin_fields(type); }
        for (auto [id, data] : type.data())
        {
            if (!visit_detail::all_fields<V>() && !is_saved(meta_of(data))) { continue; }
            if (!visit_detail::visit_field(field_of(static_cast<u32_t>(id), data), instance, v)) { break; }
        }
        if constexpr (requires { v.end_fields(); }) { v.end_fields(); }
    }

    // the same over fields_for<V>(type)
    template <typename V>
    void visit_fields(const type_t& type, std::span<const field_t> fields, any_t& instance, V& v)
    {
        if constexpr (requires { v.begin_fields(type); }) { v.begin_fields(type); }
        for (const field_t& field : fields)
        {
            if (!visit_detail::visit_field(field, instance, v)) { break; }
        }
        if constexpr (requires { v.end_fields(); }) { v.end_fields(); }
    }

    // read: a value in from a source S, built on `current` (a struct's fields the source does not name keep their
    // value). The source is asked for the target's kind and converts what it holds, or says no. A source is a cursor:
    //   bool pod(scene_value_type_e, void* out)   bool string(std::string&)   bool entity(ecs::entity_t&)
    //   any_t enumeration(const type_t&) (empty: no)   bool asset(const field_meta_t&, asset_handle_t&)
    //   bool asset_list(const field_meta_t&, std::vector<asset_handle_t>&)
    //   bool begin_list()   bool elements(F each): each(S& element) per element, false from each stops it (false)
    //   bool begin_struct()   bool fields(const type_t&, F each): each(u32_t hash, S& field) per field it holds
    //   bool missing_field(S& field)            a field the type lacks; false stops the struct (fails it)
    //   bool not_taken(const field_t&, S& field)   the field did not take the value; false stops the struct
    //   bool element_misfit(S& element)          an element that does not fit the list; false fails the list
    template <typename S>
    bool read_fields(const ctx_t& ctx, const type_t& type, any_t& object, S& s);

    template <typename S>
    any_t read_value(const ctx_t& ctx, const type_t& type, const field_meta_t* meta, value_class_t c, any_t current,
                     S& s)
    {
        switch (c.kind)
        {
        case value_kind_e::POD:
        {
            if (!current) { current = type.construct(); }
            void* bytes = current ? mutable_value_data(current) : nullptr;
            if (bytes == nullptr || !s.pod(c.pod, bytes)) { return {}; }
            return current;
        }
        case value_kind_e::STRING:
        {
            std::string str;
            if (!s.string(str)) { return {}; }
            return any_t{ctx, std::move(str)};
        }
        case value_kind_e::ENTITY:
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            if (!s.entity(entity)) { return {}; }
            return any_t{ctx, entity};
        }
        case value_kind_e::ENUM: return s.enumeration(type);
        case value_kind_e::ASSET:
        {
            asset_handle_t handle;
            if (!s.asset(*meta, handle)) { return {}; }
            return any_t{ctx, handle};
        }
        case value_kind_e::ASSET_LIST:
        {
            std::vector<asset_handle_t> handles;
            if (!s.asset_list(*meta, handles)) { return {}; }
            return any_t{ctx, std::move(handles)};
        }
        case value_kind_e::LIST:
        {
            if (!s.begin_list()) { return {}; }
            if (!current) { current = type.construct(); }
            if (!current) { return {}; }

            auto list = current.as_sequence_container();
            const type_t element_type = list.value_type();
            const value_class_t element_class = classify(element_type, nullptr);
            list.clear();
            const bool ok = s.elements(
                [&](S& element)
                {
                    any_t value = read_value(ctx, element_type, nullptr, element_class, {}, element);
                    if (!value || !value.allow_cast(element_type)) { return s.element_misfit(element); }
                    list.insert(list.end(), value);
                    return true;
                });
            return ok ? current : any_t{};
        }
        case value_kind_e::STRUCT:
        {
            if (!s.begin_struct()) { return {}; }
            if (!current) { current = type.construct(); }
            if (!current || !read_fields(ctx, type, current, s)) { return {}; }
            return current;
        }
        case value_kind_e::UNSUPPORTED: break;
        }
        return {};
    }

    namespace visit_detail
    {
        template <typename S>
        bool read_field(const ctx_t& ctx, const field_t& field, any_t& object, S& s, S& field_source)
        {
            const any_t value =
                read_value(ctx, field.type, field.meta, field.value, field.data.get(object), field_source);
            if (!value || !field.data.set(object, value)) { return s.not_taken(field, field_source); }
            return true;
        }
    } // namespace visit_detail

    template <typename S>
    bool read_fields(const ctx_t& ctx, const type_t& type, any_t& object, S& s)
    {
        return s.fields(type,
                        [&](u32_t hash, S& field_source)
                        {
                            const data_t data = type.data(hash);
                            if (!data) { return s.missing_field(field_source); }
                            return visit_detail::read_field(ctx, field_of(hash, data), object, s, field_source);
                        });
    }

    // the same over the type's saved fields_of: one not among them is looked up
    template <typename S>
    bool read_fields(const ctx_t& ctx, const type_t& type, std::span<const field_t> fields, any_t& object, S& s)
    {
        return s.fields(type,
                        [&](u32_t hash, S& field_source)
                        {
                            for (const field_t& field : fields)
                            {
                                if (field.id == hash)
                                {
                                    return visit_detail::read_field(ctx, field, object, s, field_source);
                                }
                            }
                            const data_t data = type.data(hash);
                            if (!data) { return s.missing_field(field_source); }
                            return visit_detail::read_field(ctx, field_of(hash, data), object, s, field_source);
                        });
    }
} // namespace tau::reflection
