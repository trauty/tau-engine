#include "tau/assets/data.h"

#include "tau/assets/value_io.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/reflection_visit.h"
#include "tau/serialization.h"
#include "tau/serialization_detail.h"
#include "tau/vfs.h"

#include "json/json.hpp"
#include <algorithm>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace tau::data::detail
{
    // a published value, freed when its asset drops it
    struct decoded_t
    {
        void* value = nullptr;
        void (*destroy)(void*) = nullptr;
        u32_t type_hash = 0;
        data_asset_t* owner = nullptr;
    };
} // namespace tau::data::detail

namespace tau
{
    namespace
    {
        constexpr u32_t DATA_MAGIC = 0x54414454; // "TDAT"
        constexpr u32_t DATA_VERSION = 1;

        std::mutex g_mutex;
        std::vector<data::data_type_t> g_types;
        // every published value
        std::vector<data::detail::decoded_t*> g_decoded;
        std::unordered_set<u64_t> g_warned;
        std::atomic<u32_t> g_version{1};

        // once per asset and reason
        bool first_warning(asset_handle_t asset, u32_t reason)
        { return g_warned.insert(asset.guid ^ (static_cast<u64_t>(reason) << 32)).second; }

        // locked
        void drop_decoded(data_asset_t& asset)
        {
            const data::detail::decoded_t* d = asset.decoded.ptr.exchange(nullptr, std::memory_order_acq_rel);
            if (d == nullptr) { return; }
            std::erase(g_decoded, d);
            if (d->destroy != nullptr) { d->destroy(d->value); }
            delete d;
        }

        void collect_paths(const std::vector<scene_property_t>& props, u32_t parent, std::vector<u32_t>& out)
        {
            for (const scene_property_t& prop : props)
            {
                const u32_t path = data::path_hash(parent, prop.prop_hash);
                if (prop.type == scene_value_type_e::STRUCT) { collect_paths(prop.children, path, out); }
                else
                {
                    out.push_back(path);
                }
            }
        }

        void collect_names(const std::vector<scene_property_t>& props, std::map<u32_t, std::string>& out)
        {
            for (const scene_property_t& prop : props)
            {
                if (!prop.prop_name.empty()) { out.emplace(prop.prop_hash, prop.prop_name); }
                collect_names(prop.children, out);
            }
        }

        void apply_names(std::vector<scene_property_t>& props, const std::unordered_map<u32_t, std::string>& names)
        {
            for (scene_property_t& prop : props)
            {
                if (const auto it = names.find(prop.prop_hash); it != names.end()) { prop.prop_name = it->second; }
                apply_names(prop.children, names);
            }
        }

        void load_refs(const std::vector<scene_property_t>& props, std::vector<asset_handle_t>& out)
        {
            for (const scene_property_t& prop : props)
            {
                if (prop.type == scene_value_type_e::ASSET_REF)
                {
                    const std::string path = assets::resolve(prop.guid, prop.str);
                    if (!path.empty()) { out.push_back(assets::load_ref(prop.asset_type, path)); }
                }
                else if (prop.type == scene_value_type_e::ASSET_REF_LIST)
                {
                    for (std::size_t i = 0; i < prop.strs.size(); i++)
                    {
                        const std::string path =
                            assets::resolve(i < prop.guids.size() ? prop.guids[i] : asset_guid_t{0}, prop.strs[i]);
                        if (!path.empty()) { out.push_back(assets::load_ref(prop.asset_type, path)); }
                    }
                }
                load_refs(prop.children, out);
            }
        }
    } // namespace

    std::optional<data_asset_t> asset_loader_t<data_asset_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        using namespace value_io;

        SDL_IOStream* stream = SDL_IOFromConstMem(bytes.data(), bytes.size());
        if (!stream)
        {
            TAU_LOG_ERROR("DATA", "Data asset not found: {}", path);
            return std::nullopt;
        }

        data_asset_t asset;
        u32_t magic = 0;
        u32_t version = 0;
        u32_t count = 0;
        bool ok = read_pod(stream, magic) && magic == DATA_MAGIC && read_pod(stream, version) &&
                  version == DATA_VERSION && read_pod(stream, asset.type_hash) && read_str(stream, asset.type_name) &&
                  read_pod(stream, count);

        for (u32_t i = 0; i < count && ok; i++) { ok = read_property(stream, asset.fields.emplace_back()); }

        u32_t name_count = 0;
        std::unordered_map<u32_t, std::string> names;
        ok = ok && read_pod(stream, name_count);
        for (u32_t i = 0; i < name_count && ok; i++)
        {
            u32_t hash = 0;
            std::string name;
            ok = read_pod(stream, hash) && read_str(stream, name);
            names.emplace(hash, std::move(name));
        }
        SDL_CloseIO(stream);

        if (!ok)
        {
            TAU_LOG_ERROR("DATA", "Invalid or old .taudata file, recook: {}", path);
            return std::nullopt;
        }

        apply_names(asset.fields, names);
        // saved before its type was renamed
        if (const std::optional<std::string> key = reflection::renamed_key(asset.type_name))
        {
            asset.type_name = *key;
            asset.type_hash = hash_string(*key);
        }
        // cooked before a regrouping of its type
        serialization::migrate_fields(asset.type_hash, asset.fields);
        asset.field_set = data::field_set_of(asset.fields);
        load_refs(asset.fields, asset.refs);
        asset.version = g_version.fetch_add(1, std::memory_order_relaxed);
        return asset;
    }

    void asset_loader_t<data_asset_t>::unload(data_asset_t& asset)
    {
        if (asset.decoded.ptr.load(std::memory_order_acquire) == nullptr) { return; }
        std::scoped_lock lock(g_mutex);
        drop_decoded(asset);
    }

    void asset_loader_t<data_asset_t>::deps(const data_asset_t& asset, std::vector<asset_handle_t>& out)
    { out.insert(out.end(), asset.refs.begin(), asset.refs.end()); }

    // the decoded value holds handles, they stay valid
    asset_dep_e asset_loader_t<data_asset_t>::dep_changed(data_asset_t&, asset_handle_t) { return asset_dep_e::KEEP; }
} // namespace tau

namespace tau::data
{
    namespace detail
    {
        // the same type again (a reload) replaces its entry; another type on the hash is refused
        void add_type(const data_type_t& type)
        {
            std::scoped_lock lock(g_mutex);
            for (data_type_t& existing : g_types)
            {
                if (existing.hash != type.hash) { continue; }
                if (existing.name == type.name) { existing = type; }
                else
                {
                    TAU_LOG_ERROR("DATA", "The data type '{}' has the id {:08x} of '{}': not registered", type.name,
                                  type.hash, existing.name);
                }
                return;
            }
            g_types.push_back(type);
        }

        const void* get(asset_handle_t handle, u32_t type_hash)
        {
            data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
            if (asset == nullptr) { return nullptr; }
            if (const decoded_t* d = asset->decoded.ptr.load(std::memory_order_acquire); d && d->type_hash == type_hash)
            {
                return d->value;
            }

            std::scoped_lock lock(g_mutex);
            if (asset->type_hash != type_hash)
            {
                if (first_warning(handle, 1))
                {
                    TAU_LOG_ERROR("DATA", "{} holds '{}', read as another type", assets::path_of(handle),
                                  asset->type_name);
                }
                return nullptr;
            }
            // another read published it meanwhile
            if (const decoded_t* d = asset->decoded.ptr.load(std::memory_order_acquire)) { return d->value; }

            const auto type = std::ranges::find(g_types, type_hash, &data_type_t::hash);
            reflection::ctx_t& ctx = reflection::get_engine_context();
            const reflection::type_t meta = reflection::resolve(ctx, type_hash);
            if (type == g_types.end() || !meta)
            {
                if (first_warning(handle, 2))
                {
                    TAU_LOG_ERROR("DATA", "{}: '{}' is no registered data type", assets::path_of(handle),
                                  asset->type_name);
                }
                return nullptr;
            }

            void* value = type->construct();
            reflection::any_t object = meta.from_void(value);
            serialization::detail::apply_fields(ctx, object, meta, asset->fields, {}, assets::path_of(handle));

            decoded_t* d = new decoded_t{value, type->destroy, type_hash, asset};
            g_decoded.push_back(d);
            asset->decoded.ptr.store(d, std::memory_order_release);
            return value;
        }
    } // namespace detail

    bool has_field(asset_handle_t handle, u32_t path)
    {
        const data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
        return asset != nullptr && std::ranges::binary_search(asset->field_set, path);
    }

    std::vector<data_type_t> types()
    {
        std::scoped_lock lock(g_mutex);
        return g_types;
    }

    std::optional<data_type_t> type_by_hash(u32_t hash)
    {
        std::scoped_lock lock(g_mutex);
        const auto it = std::ranges::find(g_types, hash, &data_type_t::hash);
        return it != g_types.end() ? std::optional<data_type_t>{*it} : std::nullopt;
    }

    namespace
    {
        // built by the closing module, freed once its jobs ended
        struct detached_t
        {
            void* module_base = nullptr;
            void* value = nullptr;
            void (*destroy)(void*) = nullptr;
        };
        std::vector<detached_t> g_detached;

        bool from_module(void (*destroy)(void*), void* module_base)
        { return destroy != nullptr && os::module_base_of(reinterpret_cast<const void*>(destroy)) == module_base; }

        // get() rebuilds from the next registered type
        u32_t remove_types_of(void* module_base)
        {
            std::scoped_lock lock(g_mutex);
            std::erase_if(g_decoded,
                          [module_base](detail::decoded_t* d)
                          {
                              if (!from_module(d->destroy, module_base)) { return false; }
                              d->owner->decoded.ptr.store(nullptr, std::memory_order_release);
                              g_detached.push_back({module_base, d->value, d->destroy});
                              delete d;
                              return true;
                          });
            return static_cast<u32_t>(std::erase_if(g_types, [module_base](const data_type_t& type)
                                                    { return from_module(type.destroy, module_base); }));
        }

        void release_values_of(void* module_base)
        {
            std::scoped_lock lock(g_mutex);
            std::erase_if(g_detached,
                          [module_base](const detached_t& d)
                          {
                              if (d.module_base != module_base) { return false; }
                              d.destroy(d.value);
                              return true;
                          });
        }

        const modules::unload_hook_registrar_t g_unload({"data type(s)", &remove_types_of, &release_values_of});
    } // namespace

    std::vector<u32_t> field_set_of(const std::vector<scene_property_t>& fields)
    {
        std::vector<u32_t> out;
        collect_paths(fields, 0, out);
        std::ranges::sort(out);
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    bool cook(const std::string& source_path, const std::string& output_path)
    {
        using namespace value_io;

        std::ifstream file(source_path);
        const nlohmann::json source = nlohmann::json::parse(file, nullptr, false);
        if (source.is_discarded() || !source.is_object() || !source.value("type", nlohmann::json{}).is_string())
        {
            TAU_LOG_ERROR("DATA", "A data asset is a JSON object with a \"type\": {}", source_path);
            return false;
        }

        // saved before its type was renamed: cooked as its key now
        const std::string saved_type = source["type"].get<std::string>();
        const std::string type_name = reflection::renamed_key(saved_type).value_or(saved_type);
        std::vector<scene_property_t> fields = parse_fields(source.value("fields", nlohmann::json::object()));
        serialization::migrate_fields(hash_string(type_name), fields);

        // sorted, so a cook is byte for byte the same
        std::map<u32_t, std::string> names;
        collect_names(fields, names);

        std::ostringstream out(std::ios::binary);
        write_pod(out, DATA_MAGIC);
        write_pod(out, DATA_VERSION);
        write_pod(out, hash_string(type_name));
        write_str(out, type_name);
        write_pod(out, static_cast<u32_t>(fields.size()));
        for (const scene_property_t& prop : fields) { write_property(out, prop); }
        write_pod(out, static_cast<u32_t>(names.size()));
        for (const auto& [hash, name] : names)
        {
            write_pod(out, hash);
            write_str(out, name);
        }
        return os::write_file_atomic(output_path, out.view());
    }

    std::vector<scene_property_t> parse_fields(const nlohmann::json& fields)
    {
        std::vector<scene_property_t> out;
        if (!fields.is_object()) { return out; }
        for (const auto& [key, value] : fields.items())
        {
            scene_property_t prop;
            prop.prop_hash = serialization::detail::key_to_hash(key);
            if (!serialization::detail::is_numeric_key(key)) { prop.prop_name = key; }
            if (serialization::detail::parse_value(value, key, prop)) { out.push_back(std::move(prop)); }
        }
        return out;
    }

    bool decode(u32_t type_hash, void* value, const std::vector<scene_property_t>& fields, std::string_view owner)
    {
        reflection::ctx_t& ctx = reflection::get_engine_context();
        const reflection::type_t meta = reflection::resolve(ctx, type_hash);
        if (!meta || value == nullptr) { return false; }

        reflection::any_t object = meta.from_void(value);
        serialization::detail::apply_fields(ctx, object, meta, fields, {}, std::string(owner));
        return true;
    }

    nlohmann::json encode(u32_t type_hash, void* value)
    {
        reflection::ctx_t& ctx = reflection::get_engine_context();
        const reflection::type_t meta = reflection::resolve(ctx, type_hash);
        if (!meta || value == nullptr) { return nlohmann::json::object(); }

        reflection::any_t object = meta.from_void(value);
        return serialization::detail::encode_fields(meta, object, {});
    }

    namespace
    {
        void unknown_in(const reflection::type_t& type, const std::vector<scene_property_t>& fields,
                        const std::string& prefix, std::vector<std::string>& out)
        {
            for (const scene_property_t& prop : fields)
            {
                const std::string name = prop.prop_name.empty() ? std::to_string(prop.prop_hash) : prop.prop_name;
                const reflection::data_t data = type.data(prop.prop_hash);
                if (!data) { out.push_back(prefix + name); }
                else if (prop.type == scene_value_type_e::STRUCT && reflection::is_struct(data))
                {
                    unknown_in(data.type(), prop.children, prefix + name + ".", out);
                }
            }
        }
    } // namespace

    std::vector<std::string> unknown_fields(u32_t type_hash, const std::vector<scene_property_t>& fields)
    {
        std::vector<std::string> out;
        const reflection::type_t meta = reflection::resolve(reflection::get_engine_context(), type_hash);
        if (meta) { unknown_in(meta, fields, {}, out); }
        return out;
    }

    u32_t set_fields(asset_handle_t handle, std::vector<scene_property_t> fields)
    {
        data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
        if (asset == nullptr) { return 0; }

        std::vector<asset_handle_t> refs;
        load_refs(fields, refs);

        std::scoped_lock lock(g_mutex);
        drop_decoded(*asset);
        asset->field_set = field_set_of(fields);
        asset->fields = std::move(fields);
        asset->refs = std::move(refs);
        asset->version = g_version.fetch_add(1, std::memory_order_relaxed);
        return asset->version;
    }

    u32_t peek_type(std::string_view vfs_path)
    {
        using namespace value_io;

        SDL_IOStream* stream = vfs::open_read(assets::cooked_path(get_type_id<data_asset_t>(), vfs_path));
        if (!stream) { return 0; }

        u32_t magic = 0;
        u32_t version = 0;
        u32_t hash = 0;
        const bool ok = read_pod(stream, magic) && magic == DATA_MAGIC && read_pod(stream, version) &&
                        version == DATA_VERSION && read_pod(stream, hash);
        SDL_CloseIO(stream);
        return ok ? hash : 0;
    }
} // namespace tau::data
