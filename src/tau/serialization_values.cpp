#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/guid_json.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/reflection_visit.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// one field value: reflected value <-> tagged JSON, JSON -> scene_property_t -> reflected value
namespace tau::serialization
{
    using namespace detail;

    namespace detail
    {
        template <typename T>
        nlohmann::json scalar_json(const u8_t* at)
        {
            T value;
            std::memcpy(&value, at, sizeof(T));
            return value;
        }

        nlohmann::json pod_to_json(pod_layout_t layout, const u8_t* bytes)
        {
            auto one = [&](const u8_t* at) -> nlohmann::json
            {
                switch (layout.scalar)
                {
                case scalar_e::NONE: break;
                case scalar_e::BOOL: return *at != 0;
                case scalar_e::I8: return scalar_json<i8_t>(at);
                case scalar_e::U8: return scalar_json<u8_t>(at);
                case scalar_e::I16: return scalar_json<i16_t>(at);
                case scalar_e::U16: return scalar_json<u16_t>(at);
                case scalar_e::I32: return scalar_json<i32_t>(at);
                case scalar_e::U32: return scalar_json<u32_t>(at);
                case scalar_e::I64: return scalar_json<i64_t>(at);
                case scalar_e::U64: return scalar_json<u64_t>(at);
                case scalar_e::F32: return scalar_json<f32>(at);
                case scalar_e::F64: return scalar_json<f64>(at);
                }
                return nullptr;
            };

            if (layout.count == 1) { return one(bytes); }

            nlohmann::json values = nlohmann::json::array();
            for (u32_t i = 0; i < layout.count; i++) { values.push_back(one(bytes + i * scalar_size(layout.scalar))); }
            return values;
        }

        template <typename T>
        bool scalar_from_json(const nlohmann::json& value, u8_t* at)
        {
            if (!value.is_number()) { return false; }
            // a narrow integer takes only what it holds
            if constexpr (std::is_integral_v<T> && sizeof(T) < sizeof(i64_t))
            {
                if (!value.is_number_integer()) { return false; }
                const bool fits = value.is_number_unsigned()
                                      ? value.get<u64_t>() <= static_cast<u64_t>(std::numeric_limits<T>::max())
                                      : std::in_range<T>(value.get<i64_t>());
                if (!fits) { return false; }
            }
            const T scalar = value.get<T>();
            std::memcpy(at, &scalar, sizeof(T));
            return true;
        }

        bool pod_from_json(pod_layout_t layout, const nlohmann::json& value, u8_t* out)
        {
            auto one = [&](const nlohmann::json& v, u8_t* at)
            {
                switch (layout.scalar)
                {
                case scalar_e::NONE: break;
                case scalar_e::BOOL:
                    if (!v.is_boolean() && !v.is_number()) { return false; }
                    *at = (v.is_boolean() ? v.get<bool>() : v.get<f64>() != 0.0) ? 1 : 0;
                    return true;
                case scalar_e::I8: return scalar_from_json<i8_t>(v, at);
                case scalar_e::U8: return scalar_from_json<u8_t>(v, at);
                case scalar_e::I16: return scalar_from_json<i16_t>(v, at);
                case scalar_e::U16: return scalar_from_json<u16_t>(v, at);
                case scalar_e::I32: return scalar_from_json<i32_t>(v, at);
                case scalar_e::U32: return scalar_from_json<u32_t>(v, at);
                case scalar_e::I64: return scalar_from_json<i64_t>(v, at);
                case scalar_e::U64: return scalar_from_json<u64_t>(v, at);
                case scalar_e::F32: return scalar_from_json<f32>(v, at);
                case scalar_e::F64: return scalar_from_json<f64>(v, at);
                }
                return false;
            };

            if (layout.count == 1) { return one(value, out); }
            if (!value.is_array() || value.size() != layout.count) { return false; }

            for (u32_t i = 0; i < layout.count; i++)
            {
                if (!one(value[i], out + i * scalar_size(layout.scalar))) { return false; }
            }
            return true;
        }
    } // namespace detail

    namespace
    {
        using tau::reflection::value_kind_e;

        nlohmann::json tagged(scene_value_type_e type, nlohmann::json value)
        {
            return {
                {"ty", static_cast<u8_t>(type)},
                {"v",  std::move(value)       }
            };
        }

        std::string_view enumerator_name(const tau::reflection::type_t& type, i32 value)
        {
            for (auto [id, data] : type.data())
            {
                const tau::reflection::any_t constant = data.get({});
                const tau::reflection::any_t as_int = constant.allow_cast<i32>();
                if (as_int && as_int.cast<i32>() == value) { return data.name(); }
            }
            return {};
        }

        template <typename T>
        tau::reflection::any_t scalar_any(const tau::reflection::ctx_t& ctx, const u8_t* at)
        {
            T value;
            std::memcpy(&value, at, sizeof(T));
            return tau::reflection::any_t{ctx, value};
        }

        tau::reflection::any_t scalar_any(const tau::reflection::ctx_t& ctx, scalar_e scalar, const u8_t* at)
        {
            switch (scalar)
            {
            case scalar_e::NONE: break;
            case scalar_e::BOOL: return tau::reflection::any_t{ctx, *at != 0};
            case scalar_e::I8: return scalar_any<i8_t>(ctx, at);
            case scalar_e::U8: return scalar_any<u8_t>(ctx, at);
            case scalar_e::I16: return scalar_any<i16_t>(ctx, at);
            case scalar_e::U16: return scalar_any<u16_t>(ctx, at);
            case scalar_e::I32: return scalar_any<i32_t>(ctx, at);
            case scalar_e::U32: return scalar_any<u32_t>(ctx, at);
            case scalar_e::I64: return scalar_any<i64_t>(ctx, at);
            case scalar_e::U64: return scalar_any<u64_t>(ctx, at);
            case scalar_e::F32: return scalar_any<f32>(ctx, at);
            case scalar_e::F64: return scalar_any<f64>(ctx, at);
            }
            return {};
        }

        // an integer target saturates (a float out of its range casts undefined)
        template <typename T, typename From>
        void store_cast(From value, void* out)
        {
            T cast{};
            if constexpr (std::is_integral_v<T> && std::is_floating_point_v<From>)
            {
                constexpr From lo = static_cast<From>(std::numeric_limits<T>::lowest());
                constexpr From hi = static_cast<From>(std::numeric_limits<T>::max());
                cast = !(value > lo)   ? std::numeric_limits<T>::lowest()
                       : !(value < hi) ? std::numeric_limits<T>::max()
                                       : static_cast<T>(value);
            }
            else if constexpr (std::is_integral_v<T> && std::is_integral_v<From>)
            {
                cast = std::in_range<T>(value)   ? static_cast<T>(value)
                       : std::cmp_less(value, 0) ? std::numeric_limits<T>::lowest()
                                                 : std::numeric_limits<T>::max();
            }
            else
            {
                cast = static_cast<T>(value);
            }
            std::memcpy(out, &cast, sizeof(T));
        }

        template <typename From>
        bool store_as(From value, scalar_e to, void* out)
        {
            switch (to)
            {
            case scalar_e::NONE: return false;
            case scalar_e::BOOL: store_cast<u8_t>(value != From{} ? 1 : 0, out); return true;
            case scalar_e::I8: store_cast<i8_t>(value, out); return true;
            case scalar_e::U8: store_cast<u8_t>(value, out); return true;
            case scalar_e::I16: store_cast<i16_t>(value, out); return true;
            case scalar_e::U16: store_cast<u16_t>(value, out); return true;
            case scalar_e::I32: store_cast<i32_t>(value, out); return true;
            case scalar_e::U32: store_cast<u32_t>(value, out); return true;
            case scalar_e::I64: store_cast<i64_t>(value, out); return true;
            case scalar_e::U64: store_cast<u64_t>(value, out); return true;
            case scalar_e::F32: store_cast<f32>(value, out); return true;
            case scalar_e::F64: store_cast<f64>(value, out); return true;
            }
            return false;
        }

        template <typename T>
        T load_scalar(const u8_t* at)
        {
            T value;
            std::memcpy(&value, at, sizeof(T));
            return value;
        }

        // a saved scalar into a field of another scalar type, cast as a meta conversion would
        bool convert_scalar(scalar_e from, const u8_t* at, scalar_e to, void* out)
        {
            switch (from)
            {
            case scalar_e::NONE: return false;
            case scalar_e::BOOL: return store_as<u8_t>(*at != 0 ? 1 : 0, to, out);
            case scalar_e::I8: return store_as(load_scalar<i8_t>(at), to, out);
            case scalar_e::U8: return store_as(load_scalar<u8_t>(at), to, out);
            case scalar_e::I16: return store_as(load_scalar<i16_t>(at), to, out);
            case scalar_e::U16: return store_as(load_scalar<u16_t>(at), to, out);
            case scalar_e::I32: return store_as(load_scalar<i32_t>(at), to, out);
            case scalar_e::U32: return store_as(load_scalar<u32_t>(at), to, out);
            case scalar_e::I64: return store_as(load_scalar<i64_t>(at), to, out);
            case scalar_e::U64: return store_as(load_scalar<u64_t>(at), to, out);
            case scalar_e::F32: return store_as(load_scalar<f32>(at), to, out);
            case scalar_e::F64: return store_as(load_scalar<f64>(at), to, out);
            }
            return false;
        }

        std::string asset_type_key(u64_t type_id)
        {
            const asset_type_t* type = tau::assets::type_by_id(type_id);
            return type != nullptr ? std::string(type->key) : std::string{};
        }

        u64_t asset_type_id(const nlohmann::json& value, const std::string& prop_key)
        {
            const nlohmann::json key = value.value("t", nlohmann::json{});
            const asset_type_t* type = key.is_string() ? tau::assets::type_by_key(key.get<std::string>()) : nullptr;
            if (type == nullptr)
            {
                TAU_LOG_WARN("SCENE", "Property '{}' names no known asset type ({})", prop_key, key.dump());
                return 0;
            }
            return type->id;
        }

        // reflected values out as tagged JSON ({"ty": kind, "v": value}); each value encoded pushes one entry
        struct tagged_writer_t
        {
            const entity_refs_t* refs = nullptr;
            std::vector<nlohmann::json> stack;
            // the innermost field
            std::vector<const tau::reflection::field_t*> fields;

            bool pod(scene_value_type_e tag, const void* bytes)
            {
                stack.push_back(tagged(tag, pod_to_json(pod_layout(tag), static_cast<const u8_t*>(bytes))));
                return true;
            }

            bool string(const std::string& value)
            {
                stack.push_back(tagged(scene_value_type_e::STRING, value));
                return true;
            }

            bool entity(tau::ecs::entity_t entity)
            {
                stack.push_back(tagged(scene_value_type_e::ENTITY, guid::to_json(refs->encode(entity))));
                return true;
            }

            bool enumeration(const tau::reflection::type_t& type, i32 value)
            {
                nlohmann::json out = tagged(scene_value_type_e::I32, value);
                if (const std::string_view name = enumerator_name(type, value); !name.empty()) { out["n"] = name; }
                stack.push_back(std::move(out));
                return true;
            }

            bool asset(const tau::reflection::editor_prop_t& prop, asset_handle_t handle)
            {
                nlohmann::json ref = asset_ref(handle);
                ref["t"] = asset_type_key(prop.asset_type_hash);
                stack.push_back(tagged(scene_value_type_e::ASSET_REF, std::move(ref)));
                return true;
            }

            bool asset_list(const tau::reflection::editor_prop_t& prop, std::span<const asset_handle_t> handles)
            {
                nlohmann::json entries = nlohmann::json::array();
                for (const asset_handle_t& handle : handles) { entries.push_back(asset_ref(handle)); }
                stack.push_back(tagged(scene_value_type_e::ASSET_REF_LIST,
                                       {
                                           {"t", asset_type_key(prop.asset_type_hash)},
                                           {"e", std::move(entries)                  }
                }));
                return true;
            }

            bool unsupported(const tau::reflection::type_t& type)
            {
                TAU_LOG_WARN("SCENE", "Field '{}' has unsupported type '{}' -- not saved",
                             fields.empty() ? std::string("?") : fields.back()->key(),
                             type.name().empty() ? std::string_view{"?"} : type.name());
                return false;
            }

            bool begin_list(const tau::reflection::type_t&, std::size_t)
            {
                stack.push_back(nlohmann::json::array());
                return true;
            }

            void end_element()
            {
                nlohmann::json element = std::move(stack.back());
                stack.pop_back();
                stack.back().push_back(std::move(element));
            }

            void end_list(bool ok)
            {
                nlohmann::json elements = std::move(stack.back());
                stack.pop_back();
                if (ok) { stack.push_back(tagged(scene_value_type_e::LIST, std::move(elements))); }
            }

            void begin_fields(const tau::reflection::type_t&) { stack.push_back(nlohmann::json::object()); }

            void end_struct()
            {
                nlohmann::json members = std::move(stack.back());
                stack.pop_back();
                stack.push_back(tagged(scene_value_type_e::STRUCT, std::move(members)));
            }

            bool begin_field(const tau::reflection::field_t& field)
            {
                fields.push_back(&field);
                return true;
            }

            void end_field(const tau::reflection::field_t& field, bool ok)
            {
                if (ok)
                {
                    nlohmann::json value = std::move(stack.back());
                    stack.pop_back();
                    stack.back().emplace(field.key(), std::move(value));
                }
                fields.pop_back();
            }
        };

        // scene properties in (a JSON scene parsed, a cooked one read); a cursor on one value, or on a component's
        // fields
        struct prop_source_t
        {
            const tau::reflection::ctx_t* ctx = nullptr;
            const entity_refs_t* refs = nullptr;
            const std::string* owner = nullptr;
            const scene_property_t* value = nullptr;
            // a component's fields; null: the value's children
            const std::vector<scene_property_t>* top = nullptr;
            // the component's unknown fields, kept as saved; null below it
            std::vector<std::string>* unknown = nullptr;

            prop_source_t at(const scene_property_t& child) const
            { return {ctx, refs, owner, &child, nullptr, nullptr}; }

            bool pod(scene_value_type_e tag, void* out) const
            {
                if (value->type == tag)
                {
                    std::memcpy(out, value->pod.data(), pod_size(pod_layout(tag)));
                    return true;
                }
                const pod_layout_t from = pod_layout(value->type);
                const pod_layout_t to = pod_layout(tag);
                return from.count == 1 && to.count == 1 &&
                       convert_scalar(from.scalar, value->pod.data(), to.scalar, out);
            }

            bool string(std::string& out) const
            {
                if (value->type != scene_value_type_e::STRING) { return false; }
                out = value->str;
                return true;
            }

            bool entity(tau::ecs::entity_t& out) const
            {
                if (value->type != scene_value_type_e::ENTITY) { return false; }
                out = refs->decode(value->ref);
                return true;
            }

            // by name, else by number (converted on set)
            tau::reflection::any_t enumeration(const tau::reflection::type_t& type) const
            {
                if (value->enum_name != 0)
                {
                    if (const tau::reflection::data_t enumerator = type.data(value->enum_name))
                    {
                        return enumerator.get({});
                    }
                    if (type.data().begin() != type.data().end() &&
                        first_warning(*owner + ".enum." + std::to_string(value->enum_name)))
                    {
                        TAU_LOG_WARN("SCENE",
                                     "Saved enum value '{}' on '{}' matches no enumerator, loaded by its number",
                                     describe_key(value->str, value->enum_name), *owner);
                    }
                }
                const pod_layout_t layout = pod_layout(value->type);
                return layout.count == 1 ? scalar_any(*ctx, layout.scalar, value->pod.data())
                                         : tau::reflection::any_t{};
            }

            bool asset(const tau::reflection::editor_prop_t&, asset_handle_t& out) const
            {
                if (value->type != scene_value_type_e::ASSET_REF) { return false; }
                const std::string ref = tau::assets::resolve(value->guid, value->str);
                out = ref.empty() ? asset_handle_t{} : tau::assets::load_ref(value->asset_type, ref);
                return true;
            }

            bool asset_list(const tau::reflection::editor_prop_t&, std::vector<asset_handle_t>& out) const
            {
                if (value->type != scene_value_type_e::ASSET_REF_LIST) { return false; }
                out.reserve(value->strs.size());
                for (std::size_t i = 0; i < value->strs.size(); i++)
                {
                    const std::string ref = tau::assets::resolve(
                        i < value->guids.size() ? value->guids[i] : asset_guid_t{0}, value->strs[i]);
                    out.push_back(ref.empty() ? asset_handle_t{} : tau::assets::load_ref(value->asset_type, ref));
                }
                return true;
            }

            bool begin_list() const { return value->type == scene_value_type_e::LIST; }

            template <typename F>
            bool elements(F&& each) const
            {
                for (const scene_property_t& child : value->children)
                {
                    prop_source_t element = at(child);
                    if (!each(element)) { return false; }
                }
                return true;
            }

            bool element_misfit(prop_source_t&) const
            {
                TAU_LOG_WARN("SCENE", "List element on '{}' does not fit the list, dropped", *owner);
                return true;
            }

            bool begin_struct() const { return value->type == scene_value_type_e::STRUCT; }

            // fields moved into groups since the save read from their new place
            template <typename F>
            bool fields(const tau::reflection::type_t& type, F&& each) const
            {
                const std::vector<scene_property_t>& props = top ? *top : value->children;
                const u32_t info_hash = static_cast<u32_t>(type.info().hash());
                if (has_field_moves(info_hash))
                {
                    std::vector<scene_property_t> moved = props;
                    if (migrate_fields(info_hash, moved)) { return each_of(moved, each); }
                }
                return each_of(props, each);
            }

            template <typename F>
            bool each_of(const std::vector<scene_property_t>& props, F&& each) const
            {
                for (const scene_property_t& prop : props)
                {
                    prop_source_t field = at(prop);
                    if (!each(prop.prop_hash, field)) { return false; }
                }
                return true;
            }

            bool missing_field(prop_source_t& field) const
            {
                const std::string key = describe_key(field.value->prop_name, field.value->prop_hash);
                if (unknown) { unknown->push_back(key); }
                if (first_warning(*owner + "." + key))
                {
                    TAU_LOG_WARN("SCENE", "Unknown field '{}' on '{}', {}. Renamed? stable_id{{\"{}\"}} loads it", key,
                                 *owner, unknown ? "kept as saved" : "value dropped", key);
                }
                return true;
            }

            bool not_taken(const tau::reflection::field_t&, prop_source_t& field) const
            {
                TAU_LOG_WARN("SCENE", "Field '{}' on '{}' does not take the saved value, value dropped",
                             describe_key(field.value->prop_name, field.value->prop_hash), *owner);
                return true;
            }
        };
    } // namespace

    namespace detail
    {
        bool is_numeric_key(const std::string& key)
        { return !key.empty() && key.find_first_not_of("0123456789") == std::string::npos; }

        u32_t key_to_hash(const std::string& key)
        { return is_numeric_key(key) ? static_cast<u32_t>(std::stoul(key)) : tau::hash_string(key); }

        std::string describe_key(const std::string& name, u32_t hash)
        { return name.empty() ? std::to_string(hash) : name; }

        asset_guid_t ref_guid(const nlohmann::json& ref)
        {
            const auto g = ref.is_object() ? ref.find("g") : ref.end();
            return g != ref.end() && g->is_string() ? tau::assets::parse_guid(g->get<std::string>()) : 0;
        }

        std::string ref_path(const nlohmann::json& ref)
        {
            const auto p = ref.is_object() ? ref.find("p") : ref.end();
            return p != ref.end() && p->is_string() ? p->get<std::string>() : std::string{};
        }

        // one writer per thread: its stacks keep their memory from component to component
        tagged_writer_t& scratch_writer(const entity_refs_t& refs)
        {
            thread_local tagged_writer_t writer;
            writer.refs = &refs;
            return writer;
        }

        nlohmann::json take_result(tagged_writer_t& writer)
        {
            nlohmann::json out = std::move(writer.stack.back());
            writer.stack.clear();
            return out;
        }

        nlohmann::json encode_fields(tau::reflection::type_t type, tau::reflection::any_t& instance,
                                     const entity_refs_t& refs)
        {
            tagged_writer_t& writer = scratch_writer(refs);
            tau::reflection::visit_fields(type, instance, writer);
            return take_result(writer);
        }

        nlohmann::json encode_fields(tau::reflection::type_t type, std::span<const tau::reflection::field_t> fields,
                                     tau::reflection::any_t& instance, const entity_refs_t& refs)
        {
            tagged_writer_t& writer = scratch_writer(refs);
            tau::reflection::visit_fields(type, fields, instance, writer);
            return take_result(writer);
        }

        bool parse_value(const nlohmann::json& val, const std::string& prop_key, scene_property_t& prop)
        {
            if (!val.is_object() || !val.contains("ty") || !val.contains("v"))
            {
                TAU_LOG_WARN("SCENE", "Property '{}' is not a tagged value -- skipped", prop_key);
                return false;
            }

            if (!val["ty"].is_number_integer() || val["ty"].get<i64_t>() < 0 || val["ty"].get<i64_t>() > 255)
            {
                TAU_LOG_WARN("SCENE", "Property '{}' has an unknown value type -- skipped", prop_key);
                return false;
            }
            prop.type = static_cast<scene_value_type_e>(val["ty"].get<u8_t>());
            const nlohmann::json& v = val["v"];

            if (const pod_layout_t layout = pod_layout(prop.type); layout.count > 0)
            {
                if (pod_from_json(layout, v, prop.pod.data()))
                {
                    if (const auto name = val.find("n"); prop.type == scene_value_type_e::I32 && name != val.end() &&
                                                         name->is_string() && !name->get<std::string>().empty())
                    {
                        prop.str = name->get<std::string>();
                        prop.enum_name = tau::hash_string(prop.str);
                    }
                    return true;
                }
                TAU_LOG_WARN("SCENE", "Property '{}' does not hold the value its type names -- skipped", prop_key);
                return false;
            }

            switch (prop.type)
            {
            case scene_value_type_e::STRING:
                if (!v.is_string()) { break; }
                prop.str = v.get<std::string>();
                return true;
            case scene_value_type_e::ASSET_REF:
                if (!v.is_object()) { break; }
                prop.asset_type = asset_type_id(v, prop_key);
                prop.str = ref_path(v);
                prop.guid = ref_guid(v);
                return true;
            case scene_value_type_e::ASSET_REF_LIST:
            {
                const nlohmann::json entries = v.is_object() ? v.value("e", nlohmann::json::array()) : nlohmann::json{};
                if (!entries.is_array()) { break; }
                prop.asset_type = asset_type_id(v, prop_key);
                for (const nlohmann::json& entry : entries)
                {
                    prop.strs.push_back(ref_path(entry));
                    prop.guids.push_back(ref_guid(entry));
                }
                return true;
            }
            case scene_value_type_e::ENTITY:
                if (v.is_number_integer() && v.get<i64_t>() >= 0)
                {
                    prop.ref = v.get<u64_t>() + 1;
                    prop.ref_is_index = true;
                }
                else
                {
                    prop.ref = guid::from_json(v);
                }
                return true;
            case scene_value_type_e::STRUCT:
                if (!v.is_object()) { break; }
                for (const auto& [child_key, child_val] : v.items())
                {
                    scene_property_t child;
                    child.prop_hash = key_to_hash(child_key);
                    if (!is_numeric_key(child_key)) { child.prop_name = child_key; }

                    if (parse_value(child_val, child_key, child)) { prop.children.push_back(std::move(child)); }
                }
                return true;
            case scene_value_type_e::LIST:
                if (!v.is_array()) { break; }
                for (const nlohmann::json& element : v)
                {
                    scene_property_t child;
                    if (parse_value(element, prop_key, child)) { prop.children.push_back(std::move(child)); }
                }
                return true;
            default:
                TAU_LOG_WARN("SCENE", "Property '{}' has an unknown value type -- skipped", prop_key);
                return false;
            }

            TAU_LOG_WARN("SCENE", "Property '{}' does not hold the value its type names -- skipped", prop_key);
            return false;
        }

        void adopt_index_refs(std::vector<scene_property_t>& props, bool generated_ids)
        {
            for (scene_property_t& prop : props)
            {
                if (prop.type == scene_value_type_e::ENTITY && prop.ref_is_index)
                {
                    if (!generated_ids) { prop.ref = 0; }
                    prop.ref_is_index = false;
                }
                adopt_index_refs(prop.children, generated_ids);
            }
        }

        bool first_warning(const std::string& key)
        {
            // scene decodes run on jobs
            static std::mutex mutex;
            static std::unordered_set<std::string> warned;
            const std::scoped_lock lock(mutex);
            return warned.insert(key).second;
        }

        void apply_fields(const tau::reflection::ctx_t& ctx, tau::reflection::any_t& object,
                          tau::reflection::type_t type, const std::vector<scene_property_t>& props,
                          const entity_refs_t& refs, const std::string& owner, std::vector<std::string>* unknown)
        {
            prop_source_t source{&ctx, &refs, &owner, nullptr, &props, unknown};
            tau::reflection::read_fields(ctx, type, object, source);
        }

        void apply_fields(const tau::reflection::ctx_t& ctx, tau::reflection::any_t& object,
                          tau::reflection::type_t type, std::span<const tau::reflection::field_t> fields,
                          const std::vector<scene_property_t>& props, const entity_refs_t& refs,
                          const std::string& owner, std::vector<std::string>* unknown)
        {
            prop_source_t source{&ctx, &refs, &owner, nullptr, &props, unknown};
            tau::reflection::read_fields(ctx, type, fields, object, source);
        }
    } // namespace detail
    namespace
    {
        // copied: a game library's strings go with it
        struct stored_move_t
        {
            u32_t from_hash = 0;
            // empty: the field is gone
            std::string group;
            std::string to;
        };

        struct type_moves_t
        {
            // registering game library, nullptr: engine
            void* module = nullptr;
            // data hash entry, counted at unload
            bool primary = false;
            std::vector<stored_move_t> moves;
        };

        std::mutex g_moves_mutex;
        std::unordered_map<u32_t, type_moves_t> g_moves;

        u32_t remove_moves_of(void* module_base)
        {
            std::scoped_lock lock(g_moves_mutex);
            u32_t removed = 0;
            std::erase_if(g_moves,
                          [&](const auto& entry)
                          {
                              if (entry.second.module != module_base) { return false; }
                              if (entry.second.primary) { removed += static_cast<u32_t>(entry.second.moves.size()); }
                              return true;
                          });
            return removed;
        }

        const modules::unload_hook_registrar_t g_unload({"field move(s)", &remove_moves_of});
    } // namespace

    namespace detail
    {
        bool has_field_moves(u32_t type_hash)
        {
            std::scoped_lock lock(g_moves_mutex);
            return g_moves.contains(type_hash);
        }
    } // namespace detail

    // never inlined: the return address names the registering module
    TAU_NOINLINE void register_field_moves(u32_t data_hash, u32_t info_hash, std::span<const field_move_t> moves)
    {
        type_moves_t stored{modules::base_of(TAU_CALLER_ADDRESS()), true, {}};
        for (const field_move_t& m : moves)
        {
            stored.moves.push_back({hash_string(m.from), m.group ? m.group : "", m.group && m.to ? m.to : ""});
        }

        std::scoped_lock lock(g_moves_mutex);
        g_moves[info_hash] = stored;
        g_moves[info_hash].primary = false;
        g_moves[data_hash] = std::move(stored);
    }

    bool migrate_fields(u32_t type_hash, std::vector<scene_property_t>& props)
    {
        std::vector<stored_move_t> moves;
        {
            std::scoped_lock lock(g_moves_mutex);
            const auto it = g_moves.find(type_hash);
            if (it == g_moves.end()) { return false; }
            moves = it->second.moves;
        }
        // a flat leaf under a moved key (a struct under it is the new group already)
        std::vector<std::pair<const stored_move_t*, scene_property_t>> taken;
        bool dropped = false;
        std::erase_if(props,
                      [&](scene_property_t& p)
                      {
                          if (p.type == scene_value_type_e::STRUCT) { return false; }
                          for (const stored_move_t& m : moves)
                          {
                              if (p.prop_hash != m.from_hash) { continue; }
                              if (m.group.empty()) { dropped = true; }
                              else
                              {
                                  taken.emplace_back(&m, std::move(p));
                              }
                              return true;
                          }
                          return false;
                      });
        for (auto& [m, prop] : taken)
        {
            prop.prop_hash = hash_string(m->to);
            prop.prop_name = m->to;
            const u32_t group_hash = hash_string(m->group);
            auto group =
                std::ranges::find_if(props, [&](const scene_property_t& p)
                                     { return p.prop_hash == group_hash && p.type == scene_value_type_e::STRUCT; });
            if (group == props.end())
            {
                scene_property_t g;
                g.prop_hash = group_hash;
                g.prop_name = m->group;
                g.type = scene_value_type_e::STRUCT;
                props.push_back(std::move(g));
                group = props.end() - 1;
            }
            group->children.push_back(std::move(prop));
        }
        return dropped || !taken.empty();
    }
} // namespace tau::serialization
