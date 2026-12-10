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
        using reflection::any_t;
        using reflection::type_t;
        using reflection::value_kind_e;

        bool same_name(std::string_view a, std::string_view b)
        {
            if (a.size() != b.size()) { return false; }
            for (std::size_t i = 0; i < a.size(); i++)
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

            bool pod(scene_value_type_e tag, const void* bytes)
            {
                const pod_layout_t layout = pod_layout(tag);
                nlohmann::json out = serialization::detail::pod_to_json(layout, static_cast<const u8_t*>(bytes));
                if (layout.scalar == scalar_e::F32) { tidy_floats(out); }
                return push(std::move(out));
            }

            bool string(const std::string& value) { return push(value); }
            bool entity(ecs::entity_t) { return push(nullptr); }

            bool enumeration(const type_t& type, i32 number)
            {
                for (auto [id, data] : type.data())
                {
                    const any_t constant = data.get({});
                    const any_t constant_int = constant.allow_cast<i32>();
                    if (constant_int && constant_int.cast<i32>() == number) { return push(std::string(data.name())); }
                }
                return push(number);
            }

            bool asset(const reflection::editor_prop_t&, asset_handle_t handle) { return push(asset_json(handle)); }

            bool asset_list(const reflection::editor_prop_t&, std::span<const asset_handle_t> handles)
            {
                nlohmann::json refs = nlohmann::json::array();
                for (const asset_handle_t handle : handles) { refs.push_back(asset_json(handle)); }
                return push(std::move(refs));
            }

            bool unsupported(const type_t&) { return push(nullptr); }

            bool begin_list(const type_t&, std::size_t) { return push(nlohmann::json::array()); }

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
                keys.emplace_back(field.data.name());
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

        nlohmann::json encode(const any_t& value, const reflection::editor_prop_t* prop)
        {
            any_t view = value.as_ref();
            plain_writer_t writer;
            const type_t type = view.type();
            if (!reflection::visit_value(type, prop, reflection::classify(type, prop), view, writer))
            {
                return nullptr;
            }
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

            bool pod(scene_value_type_e tag, void* out) const
            { return serialization::detail::pod_from_json(pod_layout(tag), *json, static_cast<u8_t*>(out)); }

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
            any_t enumeration(const type_t& type) const
            {
                if (!json->is_string()) { return {}; }
                for (auto [id, enumerator] : type.data())
                {
                    if (same_name(enumerator.name(), json->get_ref<const std::string&>()))
                    {
                        return enumerator.get({});
                    }
                }
                return {};
            }

            bool asset(const reflection::editor_prop_t&, asset_handle_t& out) const
            { return asset_from_json(*json, out); }

            bool asset_list(const reflection::editor_prop_t&, std::vector<asset_handle_t>& out) const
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
                for (std::size_t i = 0; i < json->size(); i++)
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

    nlohmann::json to_json(const reflection::any_t& value) { return encode(value, nullptr); }

    nlohmann::json diff(const reflection::any_t& value, const reflection::any_t& base)
    {
        nlohmann::json out = nlohmann::json::object();

        const reflection::type_t type = value.type();
        if (reflection::kind_of(type, nullptr) != value_kind_e::STRUCT || base.type() != type) { return out; }

        for (auto [id, data] : type.data())
        {
            const reflection::editor_prop_t* prop = reflection::prop_of(data);
            if (!reflection::is_saved(prop)) { continue; }

            const reflection::any_t mine = data.get(value);
            const reflection::any_t theirs = data.get(base);

            nlohmann::json changed;
            if (reflection::kind_of(data.type(), prop) == value_kind_e::STRUCT)
            {
                changed = diff(mine, theirs);
                if (changed.empty()) { continue; }
            }
            else
            {
                changed = encode(mine, prop);
                if (changed == encode(theirs, prop)) { continue; }
            }
            out[std::string(data.name())] = std::move(changed);
        }
        return out;
    }

    void apply(reflection::any_t& value, const nlohmann::json& object, std::vector<std::string>* rejected)
    {
        if (!object.is_object() || reflection::kind_of(value.type(), nullptr) != value_kind_e::STRUCT)
        {
            reject(rejected, "(root)", &object);
            return;
        }
        json_source_t source{&object, {}, rejected};
        reflection::read_fields(value.context(), value.type(), value, source);
    }
} // namespace tau::reflection_json
