#include "scene.h"

#include "tau/assets/scene_format.h"
#include "tau/assets/value_io.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/reflection.h"
#include "tau/serialization.h"

#include <string>
#include <vector>

namespace tau
{
    namespace
    {
        bool read_prefab_tags(byte_reader_t& in, scene_prefab_t& tags)
        {
            u8 flags = 0;
            if (!in.read(flags)) { return false; }
            if ((flags & SCENE_PREFAB_PART) && (!in.read(tags.instance) || !in.read(tags.source))) { return false; }
            if (flags & SCENE_PREFAB_ROOT)
            {
                tags.root = true;
                u32 removed = 0;
                if (!in.read(tags.guid) || !in.str(tags.path) || !in.read(removed)) { return false; }
                tags.removed = in.array<u64>(removed);
            }
            return in.ok && (!(flags & SCENE_PREFAB_UNRESOLVED) || in.str(tags.unresolved));
        }

        void write_prefab_tags(byte_writer_t& out, const scene_prefab_t& tags)
        {
            const bool unresolved = tags.root && !tags.unresolved.empty();
            out.write(static_cast<u8>((tags.instance != 0 ? SCENE_PREFAB_PART : 0) |
                                      (tags.root ? SCENE_PREFAB_ROOT : 0) |
                                      (unresolved ? SCENE_PREFAB_UNRESOLVED : 0)));
            if (tags.instance != 0)
            {
                out.write(tags.instance);
                out.write(tags.source);
            }
            if (tags.root)
            {
                out.write(tags.guid);
                out.str(tags.path);
                out.write(static_cast<u32>(tags.removed.size()));
                out.array(tags.removed);
            }
            if (unresolved) { out.str(tags.unresolved); }
        }
    } // namespace

    std::optional<scene_t> asset_loader_t<scene_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const scene_header_t header = in.read<scene_header_t>();
        if (!in.ok || header.magic != TAU_SCENE_MAGIC)
        {
            TAU_LOG_ERROR("SCENE", "Invalid .tauscene file: {}", path);
            return std::nullopt;
        }

        if (header.version != TAU_SCENE_VERSION)
        {
            TAU_LOG_ERROR("SCENE", "Unsupported .tauscene version {} (engine expects {}), recook: {}", header.version,
                          TAU_SCENE_VERSION, path);
            return std::nullopt;
        }

        // the smallest entity: two u64 ids, a u32 count, a u8 of prefab flags; a component: a u32 hash and count; a
        // value: a u32 hash and a u8 type
        scene_t scene;
        if (in.fits(header.entity_count, 21)) { scene.entities.resize(header.entity_count); }
        for (scene_entity_t& entity : scene.entities)
        {
            u32 component_count = 0;
            if (!in.read(entity.id) || !in.read(entity.parent) || !in.read(component_count) ||
                !in.fits(component_count, 8))
            {
                break;
            }

            entity.components.resize(component_count);
            for (scene_component_t& comp : entity.components)
            {
                u32 prop_count = 0;
                if (!in.read(comp.type_hash) || !in.read(prop_count) || !in.fits(prop_count, 5)) { break; }
                // cooked before its type was renamed
                comp.type_hash = reflection::current_key_hash(comp.type_hash);

                comp.properties.resize(prop_count);
                for (scene_property_t& prop : comp.properties)
                {
                    if (!value_io::read_property(in, prop)) { break; }
                }
            }
            if (!in.ok || !read_prefab_tags(in, entity.prefab)) { break; }
        }

        if (!in.ok)
        {
            TAU_LOG_ERROR("SCENE", "Truncated or corrupt .tauscene file: {}", path);
            return std::nullopt;
        }

        return scene;
    }
} // namespace tau

namespace tau::serialization
{
    std::vector<u8> encode_scene(const scene_t& scene)
    {
        byte_writer_t out;

        scene_header_t header;
        header.entity_count = static_cast<u32>(scene.entities.size());
        out.write(header);

        for (const scene_entity_t& entity : scene.entities)
        {
            out.write(entity.id);
            out.write(entity.parent);
            out.write(static_cast<u32>(entity.components.size()));
            for (const scene_component_t& comp : entity.components)
            {
                out.write(comp.type_hash);
                out.write(static_cast<u32>(comp.properties.size()));
                for (const scene_property_t& prop : comp.properties) { value_io::write_property(out, prop); }
            }
            write_prefab_tags(out, entity.prefab);
        }
        return std::move(out.data);
    }

    bool write_scene_binary(const scene_t& scene, const std::string& output_path)
    { return os::write_file_atomic(output_path, encode_scene(scene)); }
} // namespace tau::serialization

namespace tau::value_io
{
    constexpr u32 MAX_VALUE_DEPTH = 64;

    bool read_property(byte_reader_t& in, scene_property_t& prop, u32 depth)
    {
        u8 type_raw = 0;
        if (depth > MAX_VALUE_DEPTH) { return in.fail(); }
        if (!in.read(prop.prop_hash) || !in.read(type_raw)) { return false; }
        prop.type = static_cast<scene_value_type_e>(type_raw);

        if (prop.type == scene_value_type_e::ENUM)
        {
            prop.type = scene_value_type_e::I32;
            return in.take(prop.pod.data(), sizeof(i32)) && in.read(prop.enum_name);
        }

        if (const u32 size = pod_size(pod_layout(prop.type)); size > 0) { return in.take(prop.pod.data(), size); }

        switch (prop.type)
        {
        case scene_value_type_e::STRING: return in.str(prop.str);
        case scene_value_type_e::ASSET_REF: return in.read(prop.asset_type) && in.str(prop.str) && in.read(prop.guid);
        case scene_value_type_e::ASSET_REF_LIST:
        {
            // an entry: a u32 path length and a u64 guid at least
            u32 count = 0;
            if (!in.read(prop.asset_type) || !in.read(count) || !in.fits(count, 12)) { return false; }

            prop.children.resize(count);
            for (scene_property_t& entry : prop.children)
            {
                entry.type = scene_value_type_e::ASSET_REF;
                entry.asset_type = prop.asset_type;
                if (!in.str(entry.str) || !in.read(entry.guid)) { return false; }
            }
            return true;
        }
        case scene_value_type_e::ENTITY: return in.read(prop.ref);
        case scene_value_type_e::STRUCT:
        case scene_value_type_e::LIST:
        {
            u32 count = 0;
            if (!in.read(count) || !in.fits(count, 5)) { return false; }

            prop.children.resize(count);
            for (scene_property_t& child : prop.children)
            {
                if (!read_property(in, child, depth + 1)) { return false; }
            }
            return true;
        }
        default: break;
        }

        return in.fail();
    }

    void write_property(byte_writer_t& out, const scene_property_t& prop)
    {
        out.write(prop.prop_hash);

        if (prop.type == scene_value_type_e::I32 && prop.enum_name != 0)
        {
            out.write(static_cast<u8>(scene_value_type_e::ENUM));
            out.put(prop.pod.data(), sizeof(i32));
            out.write(prop.enum_name);
            return;
        }

        out.write(static_cast<u8>(prop.type));

        if (const u32 size = pod_size(pod_layout(prop.type)); size > 0)
        {
            out.put(prop.pod.data(), size);
            return;
        }

        switch (prop.type)
        {
        case scene_value_type_e::STRING: out.str(prop.str); break;
        case scene_value_type_e::ASSET_REF:
            out.write(prop.asset_type);
            out.str(prop.str);
            out.write(prop.guid);
            break;
        case scene_value_type_e::ASSET_REF_LIST:
            out.write(prop.asset_type);
            out.write(static_cast<u32>(prop.children.size()));
            for (const scene_property_t& entry : prop.children)
            {
                out.str(entry.str);
                out.write(entry.guid);
            }
            break;
        case scene_value_type_e::ENTITY: out.write(prop.ref); break;
        case scene_value_type_e::STRUCT:
        case scene_value_type_e::LIST:
            out.write(static_cast<u32>(prop.children.size()));
            for (const scene_property_t& child : prop.children) { write_property(out, child); }
            break;
        default: break;
        }
    }
} // namespace tau::value_io
