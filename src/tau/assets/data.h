#pragma once

#include "tau/asset.h"
#include "tau/assets/scene.h"
#include "tau/defines.h"
#include "tau/hash.h"
#include "tau/nameof.h"
#include "tau/reflection.h"

#include "json/json.hpp"
#include <atomic>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau::data::detail { struct decoded_t; } // namespace tau::data::detail

namespace tau
{
    // a reflected struct's values as an asset: <name>.data holds the type name and its fields in the scene encoding
    struct data_asset_t
    {
        static constexpr std::string_view type_key = "data";

        u32 type_hash = 0;
        std::string type_name;
        std::vector<scene_property_t> fields;
        // leaf paths present in the file, sorted (data::path_hash)
        std::vector<u32> field_set;
        // assets the fields reference, kept loaded with it
        std::vector<asset_handle_t> refs;
        // new on every load and edit
        u32 version = 0;

        // the decoded value, the data module's: published by the first read, dropped by an edit, a reload or its
        // type's library closing. A move carries none (a load moves before any read, a reload after its unload)
        struct decoded_ref_t
        {
            std::atomic<const data::detail::decoded_t*> ptr{nullptr};

            decoded_ref_t() = default;
            decoded_ref_t(decoded_ref_t&&) noexcept {}
            decoded_ref_t& operator=(decoded_ref_t&&) noexcept { return *this; }
        } decoded;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<data_asset_t>
    {
        static std::optional<data_asset_t> load(const std::string& path, std::span<const u8> bytes);
        static void unload(data_asset_t& asset);
        static void deps(const data_asset_t& asset, std::vector<asset_handle_t>& out);
        static asset_dep_e dep_changed(data_asset_t& asset, asset_handle_t dep);
    };

    // a field naming a data asset of T: saved as an asset reference, the inspector offers only T's assets
    template <typename T>
    struct data_ref_t
    {
        asset_handle_t handle;

        data_ref_t() = default;
        explicit data_ref_t(asset_handle_t untyped) : handle(untyped) {}

        bool is_valid() const { return handle.is_valid(); }
        explicit operator bool() const { return is_valid(); }
        operator asset_handle_t() const { return handle; }
        bool operator==(const data_ref_t& other) const { return handle == other.handle; }
    };
} // namespace tau

namespace tau::data
{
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

    namespace detail { TAU_ENGINE_API const void* get(asset_handle_t asset, u32 type_hash); } // namespace detail

    // decoded on first use, valid until the asset reloads or is edited, its type's library closes or collect(); null
    // while unset, loading, failed or of another type. A read takes no lock: edits, reloads and a library's close run
    // on the main thread between stages
    template <typename T>
    const T* get(asset_t<data_asset_t> asset)
    { return static_cast<const T*>(detail::get(asset.handle, reflection::type_hash<T>())); }

    template <typename T>
    const T* get(data_ref_t<T> ref)
    { return static_cast<const T*>(detail::get(ref.handle, reflection::type_hash<T>())); }

    // as get, T's defaults where it gives null (held by the calling library)
    template <typename T>
    const T& get_or_default(asset_t<data_asset_t> asset)
    {
        static const T defaults{};
        const T* value = get<T>(asset);
        return value ? *value : defaults;
    }

    template <typename T>
    const T& get_or_default(data_ref_t<T> ref)
    { return get_or_default<T>(asset_t<data_asset_t>{ref.handle}); }

    // the field path is set in the file (partial types)
    TAU_ENGINE_API bool has_field(asset_handle_t asset, u32 path);

    // the types registered with data_type<T>, in registration order
    TAU_ENGINE_API std::vector<const reflection::type_t*> types();
    // null: no data type has the hash
    TAU_ENGINE_API const reflection::type_t* type_by_hash(u32 hash);

    // leaf paths of a field list
    TAU_ENGINE_API std::vector<u32> field_set_of(const std::vector<scene_property_t>& fields);

    // source .data (JSON) -> cooked binary
    TAU_ENGINE_API bool cook(const std::string& source_path, const std::string& output_path);

    // editor and tools: values of a registered type as an untyped pointer (its type's ops)
    TAU_ENGINE_API std::vector<scene_property_t> parse_fields(const nlohmann::json& fields);
    TAU_ENGINE_API bool decode(u32 type_hash, void* value, const std::vector<scene_property_t>& fields,
                               std::string_view owner);
    // every field, tagged as in the source
    TAU_ENGINE_API nlohmann::json encode(u32 type_hash, const void* value);
    // dotted paths of fields the type does not have
    TAU_ENGINE_API std::vector<std::string> unknown_fields(u32 type_hash, const std::vector<scene_property_t>& fields);
    // replaces a loaded asset's fields (an edit), returns its new version
    TAU_ENGINE_API u32 set_fields(asset_handle_t asset, std::vector<scene_property_t> fields);
    // the type hash in a cooked file, 0 when unreadable
    TAU_ENGINE_API u32 peek_type(std::string_view vfs_path);
} // namespace tau::data

namespace tau::reflection
{
    template <typename T>
    struct asset_traits_t<data_ref_t<T>>
    {
        static constexpr bool is_asset = true;
        static constexpr u64 asset_type = get_type_id<data_asset_t>();
        static constexpr u32 data_type = type_hash<T>();
        static std::string key() { return "data_ref_t<" + std::string(type_key<T>()) + ">"; }
    };

    // a struct that data assets hold: fields as for structure<T>, no entity fields (a data asset lives in no world)
    template <typename T>
    class data_type_builder_t
    {
      public:
        data_type_builder_t(types_t& types, type_t* type) : m_types(&types), m_type(type) {}

        template <auto M, typename... A>
        data_type_builder_t& field(const A&... attrs)
        {
            if (m_type) { detail::add_member<M, true>(*m_types, m_type, attrs...); }
            return *this;
        }

        // data assets saved as old_key before: load as this type, save as its own key
        data_type_builder_t& renamed_from(const char* old_key)
        {
            if (m_type) { detail::add_alias(*m_types, old_key, type_key<T>()); }
            return *this;
        }

        data_type_builder_t& moved_fields(std::span<const field_move_t> moves)
        {
            if (m_type) { detail::add_field_moves(*m_types, type_hash<T>(), moves); }
            return *this;
        }

      private:
        types_t* m_types;
        type_t* m_type;
    };

    // label, tooltip, partial (assets set only some fields)
    template <typename T, typename... A>
    data_type_builder_t<T> data_type(types_t& types, const A&... attrs)
    {
        type_t* type = detail::define_struct<T>(types, attrs...);
        if (type) { detail::set_data_asset(type); }
        return {types, type};
    }
} // namespace tau::reflection
