#pragma once

#include "tau/reflection.h"

#include <cstring>
#include <span>
#include <string>
#include <vector>

// one recursion for reflected values: what writes a value out is a visitor (tagged JSON, the snapshot, settings JSON,
// asset roots, entity refs), what reads one in is a source (scene properties, the snapshot, settings JSON); each is a
// small struct beside its format, no rule repeated
namespace tau::reflection
{
    // visit: a value out to a visitor V. Every call is optional:
    //   static constexpr bool ALL_FIELDS     not_saved fields too (asset roots, entity refs); else saved ones only
    //   bool pod(kind_e, const void* bytes)   bool string(const std::string&)   bool entity(ecs::entity_t)
    //   bool enumeration(const type_t&, i64)   bool asset(const type_t&, asset_handle_t)
    //   bool asset_list(const type_t&, std::span<const asset_handle_t>)   bool unsupported(const type_t&)
    //   bool begin_list(const type_t& element, u32 count)   void end_element()   void end_list(bool ok)
    //   void begin_struct(const type_t&)   void end_struct()   void begin_fields(const type_t&)   void end_fields()
    //   bool begin_field(const field_t&) (false: skipped)   void end_field(const field_t&, bool ok)
    //   bool done()                          a search stops at what it looked for
    // a partial struct's unset fields are skipped, and structs with nothing set in them (not with ALL_FIELDS)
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

        // a list's elements as handles: asset_t<A> and data_ref_t<T> hold one each
        inline std::span<const asset_handle_t> handles_of(const type_t& type, const void* list)
        {
            const u32 count = type.list.size(list);
            if (count == 0) { return {}; }
            return {static_cast<const asset_handle_t*>(type.list.data(const_cast<void*>(list))), count};
        }

        // partial structs with nothing set, and nothing else
        inline bool all_unset(const type_t& type, const void* data)
        {
            if (type.kind != kind_e::STRUCT) { return false; }
            if (const set_fields_t* set = type.set_fields(data)) { return !set->any(); }
            for (const field_t& field : type.fields)
            {
                if (field.accessor() || !all_unset(*field.type, static_cast<const u8*>(data) + field.offset))
                {
                    return false;
                }
            }
            return !type.fields.empty();
        }
    } // namespace visit_detail

    template <typename V>
    void visit_fields(const type_t& type, const void* object, V& v);

    template <typename V>
    bool visit_value(const type_t& type, const void* data, V& v)
    {
        switch (type.kind)
        {
        case kind_e::BOOL:
        case kind_e::I8:
        case kind_e::U8:
        case kind_e::I16:
        case kind_e::U16:
        case kind_e::I32:
        case kind_e::U32:
        case kind_e::I64:
        case kind_e::U64:
        case kind_e::F32:
        case kind_e::F64:
        case kind_e::VEC2:
        case kind_e::VEC3:
        case kind_e::VEC4:
        case kind_e::QUAT:
            if constexpr (requires { v.pod(kind_e{}, data); }) { return v.pod(type.kind, data); }
            return true;
        case kind_e::STRING:
            if constexpr (requires { v.string(std::string{}); })
            {
                return v.string(*static_cast<const std::string*>(data));
            }
            return true;
        case kind_e::ENTITY:
            if constexpr (requires { v.entity(ecs::entity_t{}); })
            {
                return v.entity(*static_cast<const ecs::entity_t*>(data));
            }
            return true;
        case kind_e::ENUM:
            if constexpr (requires { v.enumeration(type, i64{}); })
            {
                return v.enumeration(type, enum_value(type, data));
            }
            return true;
        case kind_e::ASSET:
            if constexpr (requires { v.asset(type, asset_handle_t{}); })
            {
                return v.asset(type, *static_cast<const asset_handle_t*>(data));
            }
            return true;
        case kind_e::ASSET_LIST:
            if constexpr (requires { v.asset_list(type, std::span<const asset_handle_t>{}); })
            {
                return v.asset_list(type, visit_detail::handles_of(type, data));
            }
            return true;
        case kind_e::LIST:
        {
            const type_t& element = *type.element;
            const u32 count = type.list.size(data);
            if constexpr (requires { v.begin_list(element, u32{}); })
            {
                if (!v.begin_list(element, count)) { return false; }
            }

            const u8* at = count ? static_cast<const u8*>(type.list.data(const_cast<void*>(data))) : nullptr;
            bool ok = true;
            for (u32 i = 0; i < count; i++)
            {
                if (!visit_value(element, at + static_cast<size_t>(i) * element.size, v))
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
        case kind_e::STRUCT:
            if constexpr (requires { v.begin_struct(type); }) { v.begin_struct(type); }
            visit_fields(type, data, v);
            if constexpr (requires { v.end_struct(); }) { v.end_struct(); }
            return true;
        case kind_e::UNSUPPORTED: break;
        }
        return visit_detail::unsupported(type, v);
    }

    namespace visit_detail
    {
        template <typename V>
        bool visit_field(const field_t& field, const void* object, V& v)
        {
            if constexpr (requires { v.begin_field(field); })
            {
                if (!v.begin_field(field)) { return !done(v); }
            }
            bool ok = false;
            if (field.accessor())
            {
                value_t value(field.type);
                field.get(object, value.data());
                ok = visit_value(*field.type, value.data(), v);
            }
            else
            {
                ok = visit_value(*field.type, static_cast<const u8*>(object) + field.offset, v);
            }
            if constexpr (requires { v.end_field(field, ok); }) { v.end_field(field, ok); }
            return !done(v);
        }
    } // namespace visit_detail

    // a struct's (or a component's) fields in declaration order
    template <typename V>
    void visit_fields(const type_t& type, const void* object, V& v)
    {
        if constexpr (requires { v.begin_fields(type); }) { v.begin_fields(type); }
        const set_fields_t* set = visit_detail::all_fields<V>() ? nullptr : type.set_fields(object);
        for (const field_t& field : type.fields)
        {
            if (!visit_detail::all_fields<V>() && field.not_saved) { continue; }
            if (set && !set->has(type.index_of(field))) { continue; }
            if (!visit_detail::all_fields<V>() && !field.accessor() &&
                visit_detail::all_unset(*field.type, static_cast<const u8*>(object) + field.offset))
            {
                continue;
            }
            if (!visit_detail::visit_field(field, object, v)) { break; }
        }
        if constexpr (requires { v.end_fields(); }) { v.end_fields(); }
    }

    // one of the struct's leaves (type_t::leaves) out, without the field calls
    template <typename V>
    bool visit_leaf(const leaf_t& leaf, const void* object, V& v)
    {
        const field_t& field = *leaf.field;
        const void* at = static_cast<const u8*>(object) + leaf.offset;
        if (!field.accessor()) { return visit_value(*field.type, at, v); }
        value_t value(field.type);
        field.get(at, value.data());
        return visit_value(*field.type, value.data(), v);
    }

    // read: a value in from a source S, in place (a struct's fields the source does not name keep their value). The
    // source is asked for the target's kind and converts what it holds, or says no (the value untouched). A source is
    // a cursor:
    //   bool pod(kind_e, void* out)   bool string(std::string&)   bool entity(ecs::entity_t&)
    //   bool enumeration(const type_t&, i64&) (by name or number)   bool asset(const type_t&, asset_handle_t&)
    //   bool asset_list(const type_t&, std::vector<asset_handle_t>&)
    //   bool begin_list()   bool elements(F each): each(S& element) per element, false from each stops it (false)
    //   bool begin_struct()   bool fields(const type_t&, F each): each(u32 hash, S& field) per field it holds
    //   bool missing_field(S& field)            a field the type lacks; false stops the struct (fails it)
    //   bool not_taken(const field_t&, S& field)   the field did not take the value; false stops the struct
    //   bool element_misfit(S& element)          an element that does not fit the list; false fails the list
    template <typename S>
    bool read_fields(const type_t& type, void* object, S& s);

    template <typename S>
    bool read_value(const type_t& type, void* data, S& s)
    {
        switch (type.kind)
        {
        case kind_e::BOOL:
        case kind_e::I8:
        case kind_e::U8:
        case kind_e::I16:
        case kind_e::U16:
        case kind_e::I32:
        case kind_e::U32:
        case kind_e::I64:
        case kind_e::U64:
        case kind_e::F32:
        case kind_e::F64:
        case kind_e::VEC2:
        case kind_e::VEC3:
        case kind_e::VEC4:
        case kind_e::QUAT: return s.pod(type.kind, data);
        case kind_e::STRING: return s.string(*static_cast<std::string*>(data));
        case kind_e::ENTITY: return s.entity(*static_cast<ecs::entity_t*>(data));
        case kind_e::ENUM:
        {
            i64 value = 0;
            if (!s.enumeration(type, value)) { return false; }
            set_enum_value(type, data, value);
            return true;
        }
        case kind_e::ASSET:
        {
            asset_handle_t handle;
            if (!s.asset(type, handle)) { return false; }
            *static_cast<asset_handle_t*>(data) = handle;
            return true;
        }
        case kind_e::ASSET_LIST:
        {
            std::vector<asset_handle_t> handles;
            if (!s.asset_list(type, handles)) { return false; }
            const u32 count = static_cast<u32>(handles.size());
            type.list.resize(data, count);
            if (count > 0) { std::memcpy(type.list.data(data), handles.data(), count * sizeof(asset_handle_t)); }
            return true;
        }
        case kind_e::LIST:
        {
            if (!s.begin_list()) { return false; }
            const type_t& element = *type.element;
            type.list.resize(data, 0);
            return s.elements(
                [&](S& element_source)
                {
                    const u32 index = type.list.size(data);
                    type.list.insert(data, index, nullptr);
                    void* at = static_cast<u8*>(type.list.data(data)) + static_cast<size_t>(index) * element.size;
                    if (read_value(element, at, element_source)) { return true; }
                    type.list.erase(data, index);
                    return s.element_misfit(element_source);
                });
        }
        case kind_e::STRUCT:
            if (!s.begin_struct()) { return false; }
            return read_fields(type, data, s);
        case kind_e::UNSUPPORTED: break;
        }
        return false;
    }

    namespace visit_detail
    {
        template <typename S>
        bool read_field(const type_t& type, const field_t& field, void* object, S& s, S& field_source)
        {
            if (field.accessor())
            {
                value_t value(field.type);
                field.get(object, value.data());
                if (!read_value(*field.type, value.data(), field_source)) { return s.not_taken(field, field_source); }
                field.set(object, value.data());
            }
            else if (!read_value(*field.type, static_cast<u8*>(object) + field.offset, field_source))
            {
                return s.not_taken(field, field_source);
            }
            if (set_fields_t* set = type.set_fields(object)) { set->add(type.index_of(field)); }
            return true;
        }
    } // namespace visit_detail

    template <typename S>
    bool read_fields(const type_t& type, void* object, S& s)
    {
        return s.fields(type,
                        [&](u32 hash, S& field_source)
                        {
                            const field_t* field = type.field(hash);
                            if (!field) { return s.missing_field(field_source); }
                            return visit_detail::read_field(type, *field, object, s, field_source);
                        });
    }

    // one of the struct's leaves in, without the field calls
    template <typename S>
    bool read_leaf(const leaf_t& leaf, void* object, S& s)
    {
        const field_t& field = *leaf.field;
        void* at = static_cast<u8*>(object) + leaf.offset;
        if (!field.accessor()) { return read_value(*field.type, at, s); }
        value_t value(field.type);
        field.get(at, value.data());
        if (!read_value(*field.type, value.data(), s)) { return false; }
        field.set(at, value.data());
        return true;
    }
} // namespace tau::reflection
