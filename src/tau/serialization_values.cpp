#include "tau/asset.h"
#include "tau/assets/scene_format.h"
#include "tau/guid_json.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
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
        tau::reflection::any_t scalar_any(tau::reflection::ctx_t& ctx, const u8_t* at)
        {
            T value;
            std::memcpy(&value, at, sizeof(T));
            return tau::reflection::any_t{ctx, value};
        }

        tau::reflection::any_t scalar_any(tau::reflection::ctx_t& ctx, scalar_e scalar, const u8_t* at)
        {
            switch (scalar)
            {
            case scalar_e::NONE: break;
            case scalar_e::BOOL: return tau::reflection::any_t{ctx, *at != 0};
            case scalar_e::I32: return scalar_any<i32_t>(ctx, at);
            case scalar_e::U32: return scalar_any<u32_t>(ctx, at);
            case scalar_e::I64: return scalar_any<i64_t>(ctx, at);
            case scalar_e::U64: return scalar_any<u64_t>(ctx, at);
            case scalar_e::F32: return scalar_any<f32>(ctx, at);
            case scalar_e::F64: return scalar_any<f64>(ctx, at);
            }
            return {};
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

        nlohmann::json encode_value(tau::reflection::ctx_t& ctx, tau::reflection::type_t type,
                                    tau::reflection::any_t& value, const entity_refs_t& refs, const std::string& field)
        {
            if (const std::optional<scene_value_type_e> tag = tau::reflection::pod_tag(type))
            {
                const u8_t* bytes = static_cast<const u8_t*>(tau::reflection::value_data(value));
                if (!bytes) { return {}; }
                return tagged(*tag, pod_to_json(pod_layout(*tag), bytes));
            }
            if (type == tau::reflection::resolve<std::string>(ctx))
            {
                return tagged(scene_value_type_e::STRING, value.cast<std::string>());
            }
            if (type == tau::reflection::resolve<tau::ecs::entity_t>(ctx))
            {
                return tagged(scene_value_type_e::ENTITY, guid::to_json(refs.encode(value.cast<tau::ecs::entity_t>())));
            }

            if (type.is_enum())
            {
                const tau::reflection::any_t as_int = std::as_const(value).allow_cast<i32>();
                if (as_int)
                {
                    nlohmann::json out = tagged(scene_value_type_e::I32, as_int.cast<i32>());
                    if (const std::string_view name = enumerator_name(type, as_int.cast<i32>()); !name.empty())
                    {
                        out["n"] = name;
                    }
                    return out;
                }
            }
            else if (type.is_sequence_container())
            {
                auto list = value.as_sequence_container();
                const tau::reflection::type_t element_type = list.value_type();

                nlohmann::json elements = nlohmann::json::array();
                for (tau::reflection::any_t element : list)
                {
                    nlohmann::json encoded = encode_value(ctx, element_type, element, refs, field);
                    if (encoded.is_null()) { return {}; }
                    elements.push_back(std::move(encoded));
                }
                return tagged(scene_value_type_e::LIST, std::move(elements));
            }
            else if (type.data().begin() != type.data().end())
            {
                return tagged(scene_value_type_e::STRUCT, encode_fields(ctx, type, value, refs));
            }

            TAU_LOG_WARN("SCENE", "Field '{}' has unsupported type '{}' -- not saved", field,
                         type.name().empty() ? std::string_view{"?"} : type.name());
            return {};
        }

        // built on `current` so fields missing from the file keep their value, empty when nothing applies
        tau::reflection::any_t decode_value(tau::reflection::ctx_t& ctx, const scene_property_t& prop,
                                            tau::reflection::type_t type, tau::reflection::any_t current,
                                            const entity_refs_t& refs, const std::string& owner)
        {
            if (prop.enum_name != 0 && type.is_enum())
            {
                if (const tau::reflection::data_t enumerator = type.data(prop.enum_name)) { return enumerator.get({}); }
                if (type.data().begin() != type.data().end() &&
                    first_warning(owner + ".enum." + std::to_string(prop.enum_name)))
                {
                    TAU_LOG_WARN("SCENE", "Saved enum value '{}' on '{}' matches no enumerator, loaded by its number",
                                 describe_key(prop.str, prop.enum_name), owner);
                }
            }

            if (const pod_layout_t layout = pod_layout(prop.type); layout.count > 0)
            {
                if (tau::reflection::pod_tag(type) == prop.type)
                {
                    if (!current) { current = type.construct(); }
                    void* target = current ? tau::reflection::mutable_value_data(current) : nullptr;
                    if (!target) { return {}; }
                    std::memcpy(target, prop.pod.data(), pod_size(layout));
                    return current;
                }
                // other scalars and enums: converted on set
                return layout.count == 1 ? scalar_any(ctx, layout.scalar, prop.pod.data()) : tau::reflection::any_t{};
            }

            switch (prop.type)
            {
            case scene_value_type_e::STRING: return tau::reflection::any_t{ctx, prop.str};
            case scene_value_type_e::ENTITY: return tau::reflection::any_t{ctx, refs.decode(prop.ref)};
            case scene_value_type_e::ASSET_REF:
            {
                const std::string ref = tau::assets::resolve(prop.guid, prop.str);
                if (ref.empty()) { return tau::reflection::any_t{ctx, asset_handle_t{}}; }
                return tau::reflection::any_t{ctx, tau::assets::load_ref(prop.asset_type, ref)};
            }
            case scene_value_type_e::ASSET_REF_LIST:
            {
                std::vector<asset_handle_t> list;
                list.reserve(prop.strs.size());
                for (std::size_t i = 0; i < prop.strs.size(); i++)
                {
                    const std::string ref =
                        tau::assets::resolve(i < prop.guids.size() ? prop.guids[i] : asset_guid_t{0}, prop.strs[i]);
                    list.push_back(ref.empty() ? asset_handle_t{} : tau::assets::load_ref(prop.asset_type, ref));
                }
                return tau::reflection::any_t{ctx, std::move(list)};
            }
            case scene_value_type_e::STRUCT:
            {
                if (!current) { current = type.construct(); }
                if (!current) { return {}; }

                apply_fields(ctx, current, type, prop.children, refs, owner);
                return current;
            }
            case scene_value_type_e::LIST:
            {
                if (!current) { current = type.construct(); }
                if (!current || !type.is_sequence_container()) { return {}; }

                auto list = current.as_sequence_container();
                const tau::reflection::type_t element_type = list.value_type();

                list.clear();
                for (const scene_property_t& child : prop.children)
                {
                    tau::reflection::any_t element = decode_value(ctx, child, element_type, {}, refs, owner);
                    if (!element || !element.allow_cast(element_type))
                    {
                        TAU_LOG_WARN("SCENE", "List element on '{}' does not fit the list, dropped", owner);
                        continue;
                    }
                    list.insert(list.end(), element);
                }
                return current;
            }
            default: break;
            }

            return {};
        }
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

        nlohmann::json encode_fields(tau::reflection::ctx_t& ctx, tau::reflection::type_t type,
                                     tau::reflection::any_t& instance, const entity_refs_t& refs)
        {
            nlohmann::json fields = nlohmann::json::object();

            for (auto [data_id, data] : type.data())
            {
                tau::reflection::editor_prop_t* prop = static_cast<tau::reflection::editor_prop_t*>(data.custom());
                if (prop && has_flag(prop->flags, tau::reflection::prop_flags_e::NOT_SAVED)) { continue; }

                tau::reflection::any_t field_value = data.get(instance);
                const std::string prop_key = tau::reflection::meta_key(data.name(), data_id);
                if (prop && prop->asset_type_hash != 0 && prop->is_list)
                {
                    nlohmann::json entries = nlohmann::json::array();
                    for (const asset_handle_t& handle : tau::reflection::assets_of(field_value))
                    {
                        entries.push_back(asset_ref(handle));
                    }

                    fields[prop_key] =
                        tagged(scene_value_type_e::ASSET_REF_LIST,
                               {
                                   {"t", asset_type_key(prop->asset_type_hash)},
                                   {"e", std::move(entries)                   }
                    });
                    continue;
                }

                if (prop && prop->asset_type_hash != 0)
                {
                    nlohmann::json ref = asset_ref(tau::reflection::asset_of(field_value));
                    ref["t"] = asset_type_key(prop->asset_type_hash);
                    fields[prop_key] = tagged(scene_value_type_e::ASSET_REF, std::move(ref));
                    continue;
                }

                nlohmann::json encoded = encode_value(ctx, data.type(), field_value, refs, prop_key);
                if (!encoded.is_null()) { fields[prop_key] = std::move(encoded); }
            }

            return fields;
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
            static std::unordered_set<std::string> warned;
            return warned.insert(key).second;
        }

        void apply_fields(tau::reflection::ctx_t& ctx, tau::reflection::any_t& object, tau::reflection::type_t type,
                          const std::vector<scene_property_t>& props, const entity_refs_t& refs,
                          const std::string& owner, std::vector<std::string>* unknown)
        {
            if (has_field_moves(static_cast<u32_t>(type.info().hash())))
            {
                std::vector<scene_property_t> moved = props;
                if (migrate_fields(static_cast<u32_t>(type.info().hash()), moved))
                {
                    apply_fields(ctx, object, type, moved, refs, owner, unknown);
                    return;
                }
            }
            for (const scene_property_t& prop : props)
            {
                tau::reflection::data_t data = type.data(prop.prop_hash);
                if (!data)
                {
                    const std::string key = describe_key(prop.prop_name, prop.prop_hash);
                    if (unknown) { unknown->push_back(key); }
                    if (first_warning(owner + "." + key))
                    {
                        TAU_LOG_WARN("SCENE", "Unknown field '{}' on '{}', {}. Renamed? stable_id{{\"{}\"}} loads it",
                                     key, owner, unknown ? "kept as saved" : "value dropped", key);
                    }
                    continue;
                }

                tau::reflection::any_t value = decode_value(ctx, prop, data.type(), data.get(object), refs, owner);
                if (value && !data.set(object, value))
                {
                    TAU_LOG_WARN("SCENE", "Field '{}' on '{}' does not take the saved value, value dropped",
                                 describe_key(prop.prop_name, prop.prop_hash), owner);
                }
            }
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
