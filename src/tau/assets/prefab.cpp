#include "prefab.h"

#include "tau/assets/prefab_format.h"
#include "tau/assets/scene_format.h"
#include "tau/assets/value_io.h"
#include "tau/log.h"
#include "tau/serialization.h"

#include <SDL3/SDL_iostream.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <sstream>
#include <vector>

namespace tau
{
    namespace
    {
        std::atomic<u32_t> g_generation{1};

        bool read_refs(SDL_IOStream* stream, u32_t count, u64_t type_id, std::vector<prefab_ref_t>& out)
        {
            using namespace value_io;
            // a ref takes 20 bytes at least
            if (count > remaining(stream) / 20) { return false; }
            out.resize(count);
            for (prefab_ref_t& ref : out)
            {
                ref.type_id = type_id;
                if ((type_id == 0 && !read_pod(stream, ref.type_id)) || !read_pod(stream, ref.guid) ||
                    !read_str(stream, ref.path))
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    u32_t prefab_t::next_generation() { return g_generation.fetch_add(1, std::memory_order_relaxed); }

    std::optional<prefab_t> asset_loader_t<prefab_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        using namespace value_io;

        SDL_IOStream* stream = SDL_IOFromConstMem(bytes.data(), bytes.size());
        if (!stream) { return std::nullopt; }

        prefab_header_t header;
        std::vector<prefab_ref_t> assets;
        std::vector<prefab_ref_t> nested;
        bool ok = read_pod(stream, header) && header.magic == TAU_PREFAB_MAGIC &&
                  header.version == TAU_PREFAB_VERSION && read_refs(stream, header.asset_count, 0, assets) &&
                  read_refs(stream, header.nested_count, get_type_id<prefab_t>(), nested);
        const u64_t at = ok ? static_cast<u64_t>(SDL_TellIO(stream)) : 0;
        SDL_CloseIO(stream);

        // the flat image's own header too: a cook from before a scene format change
        scene_header_t flat_header;
        ok = ok && at + header.flat_size + header.source_size == bytes.size() &&
             header.flat_size >= sizeof(scene_header_t);
        if (ok) { std::memcpy(&flat_header, bytes.data() + at, sizeof(flat_header)); }
        if (!ok || flat_header.magic != TAU_SCENE_MAGIC || flat_header.version != TAU_SCENE_VERSION)
        {
            TAU_LOG_ERROR("PREFAB", "Not a prefab of this engine version, recook: {}", path);
            return std::nullopt;
        }

        prefab_t prefab;
        prefab.flat.assign(bytes.begin() + static_cast<std::ptrdiff_t>(at),
                           bytes.begin() + static_cast<std::ptrdiff_t>(at + header.flat_size));
        if (assets::keeps_sources())
        {
            prefab.source = nlohmann::json::from_cbor(bytes.subspan(at + header.flat_size), true, false);
            if (!prefab.source.is_object())
            {
                TAU_LOG_ERROR("PREFAB", "Its source is not readable, recook: {}", path);
                return std::nullopt;
            }
            // cooked before one of its types was renamed or migrated
            serialization::migrate_entities(prefab.source, path);
        }
        prefab.refs = serialization::load_prefab_refs(assets, nested);
        prefab.generation = prefab_t::next_generation();
        return prefab;
    }

    void asset_loader_t<prefab_t>::deps(const prefab_t& prefab, std::vector<asset_handle_t>& out)
    { out.insert(out.end(), prefab.refs.begin(), prefab.refs.end()); }
} // namespace tau

namespace tau::serialization
{
    std::string encode_prefab(std::span<const prefab_ref_t> assets, std::span<const prefab_ref_t> nested,
                              std::string_view flat, const nlohmann::json& source)
    {
        using namespace value_io;

        const std::vector<u8_t> cbor = nlohmann::json::to_cbor(source);
        std::ostringstream out(std::ios::binary);

        prefab_header_t header;
        header.asset_count = static_cast<u32_t>(assets.size());
        header.nested_count = static_cast<u32_t>(nested.size());
        header.flat_size = static_cast<u32_t>(flat.size());
        header.source_size = static_cast<u32_t>(cbor.size());
        write_pod(out, header);

        for (const prefab_ref_t& ref : assets)
        {
            write_pod(out, ref.type_id);
            write_pod(out, ref.guid);
            write_str(out, ref.path);
        }
        for (const prefab_ref_t& ref : nested)
        {
            write_pod(out, ref.guid);
            write_str(out, ref.path);
        }
        out.write(flat.data(), static_cast<std::streamsize>(flat.size()));
        out.write(reinterpret_cast<const char*>(cbor.data()), static_cast<std::streamsize>(cbor.size()));
        return std::move(out).str();
    }

    std::vector<asset_handle_t> load_prefab_refs(std::span<const prefab_ref_t> assets,
                                                 std::span<const prefab_ref_t> nested)
    {
        std::vector<asset_handle_t> out;
        const auto load = [&out](const prefab_ref_t& ref)
        {
            const std::string path = assets::resolve(ref.guid, ref.path);
            if (ref.type_id == 0 || path.empty()) { return; }
            if (const asset_handle_t handle = assets::load_ref(ref.type_id, path); handle.is_valid())
            {
                out.push_back(handle);
            }
        };
        for (const prefab_ref_t& ref : assets) { load(ref); }
        if (assets::keeps_sources())
        {
            for (const prefab_ref_t& ref : nested) { load(ref); }
        }

        std::sort(out.begin(), out.end(),
                  [](const asset_handle_t& a, const asset_handle_t& b) { return a.guid < b.guid; });
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
} // namespace tau::serialization
