#include "tau/reflection_json.h"

#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/hash.h"
#include "tau/reflection_visit.h"
#include "tau/serialization_detail.h"

#include <cctype>
#include <cmath>
#include <span>
#include <string_view>
#include <utility>

namespace tau::reflection_json
{
    namespace
    {
        using reflection::kind_e;
        using reflection::type_t;

        bool same_name(std::string_view a, std::string_view b)
        {
            if (a.size() != b.size()) { return false; }
            for (size_t i = 0; i < a.size(); i++)
            {
                if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
                {
                    return false;
                }
            }
            return true;
        }

        void tidy_floats(nlohmann::json& value)
        {
            if (value.is_number_float()) { value = std::round(value.get<f64>() * 1e6) / 1e6; }
            else if (value.is_array())
            {
                for (nlohmann::json& element : value) { tidy_floats(element); }
            }
        }

        nlohmann::json asset_json(asset_handle_t handle)
        {
            return {
                {"g", assets::guid_text(handle.guid)                            },
                {"p", handle.guid != 0 ? assets::path_of(handle) : std::string{}}
            };
        }

        bool asset_from_json(const nlohmann::json& json, asset_handle_t& out)
        {
            if (json.is_null())
            {
                out = {};
                return true;
            }
            if (!json.is_object()) { return false; }

            asset_guid_t guid = assets::parse_guid(json.value("g", std::string{}));
            if (guid == 0) { guid = assets::guid_of(json.value("p", std::string{})); }
            out = asset_handle_t{guid};
            return true;
        }

        void reject(std::vector<std::string>* rejected, const std::string& path, const nlohmann::json* value = nullptr)
        {
            if (rejected) { rejected->push_back(value ? path + ": " + value->dump() : path); }
        }

        // values out as plain JSON: enums by name, asset refs as {"g", "p"}, floats tidied; what it cannot write is
        // null (a list keeps the slot). A settings file lives in no world: an entity is null
        struct plain_writer_t
        {
            std::vector<nlohmann::json> stack;
            std::vector<std::string> keys;

            bool push(nlohmann::json value)
            {
                stack.push_back(std::move(value));
                return true;
            }

            bool pod(kind_e kind, const void* bytes)
            {
                const pod_layout_t layout = reflection::layout_of(kind);
                nlohmann::json out = serialization::detail::pod_to_json(layout, static_cast<const u8*>(bytes));
                if (layout.scalar == scalar_e::F32) { tidy_floats(out); }
                return push(std::move(out));
            }

            bool string(const std::string& value) { return push(value); }
            bool entity(ecs::entity_t) { return push(nullptr); }

            bool enumeration(const type_t& type, i64 number)
            {
                if (const reflection::enumerator_t* e = type.enumerator_by_value(number))
                {
                    return push(std::string(e->name));
                }
                return push(static_cast<i32>(number));
            }

            bool asset(const type_t&, asset_handle_t handle) { return push(asset_json(handle)); }

            bool asset_list(const type_t&, std::span<const asset_handle_t> handles)
            {
                nlohmann::json refs = nlohmann::json::array();
                for (const asset_handle_t handle : handles) { refs.push_back(asset_json(handle)); }
                return push(std::move(refs));
            }

            bool unsupported(const type_t&) { return push(nullptr); }

            bool begin_list(const type_t&, u32) { return push(nlohmann::json::array()); }

            void end_element()
            {
                nlohmann::json element = std::move(stack.back());
                stack.pop_back();
                stack.back().push_back(std::move(element));
            }

            void end_list(bool ok)
            {
                if (!ok) { stack.pop_back(); }
            }

            void begin_fields(const type_t&) { stack.push_back(nlohmann::json::object()); }

            bool begin_field(const reflection::field_t& field)
            {
                keys.emplace_back(field.name);
                return true;
            }

            void end_field(const reflection::field_t&, bool ok)
            {
                nlohmann::json value = nullptr;
                if (ok)
                {
                    value = std::move(stack.back());
                    stack.pop_back();
                }
                stack.back()[keys.back()] = std::move(value);
                keys.pop_back();
            }
        };

        nlohmann::json encode(const type_t& type, const void* data)
        {
            plain_writer_t writer;
            if (!reflection::visit_value(type, data, writer)) { return nullptr; }
            return std::move(writer.stack.back());
        }

        // plain JSON in, asked for the target's kind; what does not fit lands in `rejected` as its path
        struct json_source_t
        {
            const nlohmann::json* json = nullptr;
            std::string path;
            std::vector<std::string>* rejected = nullptr;

            json_source_t at(const nlohmann::json& child, std::string child_path) const
            { return {&child, std::move(child_path), rejected}; }

            bool pod(kind_e kind, void* out) const
            { return serialization::detail::pod_from_json(reflection::layout_of(kind), *json, static_cast<u8*>(out)); }

            bool string(std::string& out) const
            {
                if (!json->is_string()) { return false; }
                out = json->get<std::string>();
                return true;
            }

            // only null: a settings file names no entity
            bool entity(ecs::entity_t& out) const
            {
                if (!json->is_null()) { return false; }
                out = ecs::NULL_ENTITY;
                return true;
            }

            // by name, any case
            bool enumeration(const type_t& type, i64& out) const
            {
                if (!json->is_string()) { return false; }
                for (const reflection::enumerator_t& e : type.enumerators)
                {
                    if (same_name(e.name, json->get_ref<const std::string&>()))
                    {
                        out = e.value;
                        return true;
                    }
                }
                return false;
            }

            bool asset(const type_t&, asset_handle_t& out) const { return asset_from_json(*json, out); }

            bool asset_list(const type_t&, std::vector<asset_handle_t>& out) const
            {
                if (!json->is_array()) { return false; }
                for (const nlohmann::json& element : *json)
                {
                    if (!asset_from_json(element, out.emplace_back())) { return false; }
                }
                return true;
            }

            bool begin_list() const { return json->is_array(); }

            template <typename F>
            bool elements(F&& each) const
            {
                for (size_t i = 0; i < json->size(); i++)
                {
                    json_source_t element = at((*json)[i], path + "[" + std::to_string(i) + "]");
                    if (!each(element)) { return false; }
                }
                return true;
            }

            bool element_misfit(json_source_t& element) const
            {
                reject(rejected, element.path, element.json);
                return true;
            }

            bool begin_struct() const { return json->is_object(); }

            template <typename F>
            bool fields(const type_t&, F&& each) const
            {
                for (const auto& [key, value] : json->items())
                {
                    json_source_t field = at(value, path.empty() ? key : path + "." + key);
                    if (!each(hash_string(key), field)) { return false; }
                }
                return true;
            }

            bool missing_field(json_source_t& field) const
            {
                reject(rejected, field.path);
                return true;
            }

            bool not_taken(const reflection::field_t&, json_source_t& field) const
            {
                reject(rejected, field.path, field.json);
                return true;
            }
        };
    } // namespace

    nlohmann::json to_json(reflection::cref_t value) { return value ? encode(*value.type, value.data) : nullptr; }

    nlohmann::json diff(reflection::cref_t value, reflection::cref_t base)
    {
        nlohmann::json out = nlohmann::json::object();
        if (!value || !base || value.type->kind != kind_e::STRUCT || base.type != value.type) { return out; }

        for (const reflection::field_t& field : value.type->fields)
        {
            if (field.not_saved) { continue; }

            // an accessor's value goes through a copy
            reflection::value_t mine_copy;
            reflection::value_t theirs_copy;
            const void* mine = static_cast<const u8*>(value.data) + field.offset;
            const void* theirs = static_cast<const u8*>(base.data) + field.offset;
            if (field.accessor())
            {
                mine_copy = reflection::value_t(field.type);
                theirs_copy = reflection::value_t(field.type);
                field.get(value.data, mine_copy.data());
                field.get(base.data, theirs_copy.data());
                mine = mine_copy.data();
                theirs = theirs_copy.data();
            }

            nlohmann::json changed;
            if (field.type->kind == kind_e::STRUCT)
            {
                changed = diff({field.type, mine}, {field.type, theirs});
                if (changed.empty()) { continue; }
            }
            else
            {
                changed = encode(*field.type, mine);
                if (changed == encode(*field.type, theirs)) { continue; }
            }
            out[std::string(field.name)] = std::move(changed);
        }
        return out;
    }

    void apply(reflection::ref_t value, const nlohmann::json& object, std::vector<std::string>* rejected)
    {
        if (!object.is_object() || !value || value.type->kind != kind_e::STRUCT)
        {
            reject(rejected, "(root)", &object);
            return;
        }
        json_source_t source{&object, {}, rejected};
        reflection::read_fields(*value.type, value.data, source);
    }
} // namespace tau::reflection_json
