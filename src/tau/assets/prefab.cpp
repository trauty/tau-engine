#include "prefab.h"

#include "tau/assets/prefab_format.h"
#include "tau/assets/scene_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/serialization.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace tau
{
    namespace
    {
        std::atomic<u32> g_generation{1};

        bool read_refs(byte_reader_t& in, u32 count, u64 type_id, std::vector<prefab_ref_t>& out)
        {
            // a ref: a u64 guid and a u32 path length at least
            if (!in.fits(count, 12)) { return false; }
            out.resize(count);
            for (prefab_ref_t& ref : out)
            {
                ref.type_id = type_id;
                if ((type_id == 0 && !in.read(ref.type_id)) || !in.read(ref.guid) || !in.str(ref.path))
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    u32 prefab_t::next_generation() { return g_generation.fetch_add(1, std::memory_order_relaxed); }

    std::optional<prefab_t> asset_loader_t<prefab_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const prefab_header_t header = in.read<prefab_header_t>();
        std::vector<prefab_ref_t> assets;
        std::vector<prefab_ref_t> nested;
        const bool ok = in.ok && header.magic == TAU_PREFAB_MAGIC && header.version == TAU_PREFAB_VERSION &&
                        read_refs(in, header.asset_count, 0, assets) &&
                        read_refs(in, header.nested_count, get_type_id<prefab_t>(), nested);
        const std::span<const u8> flat = in.view(header.flat_size);
        const std::span<const u8> source = in.view(header.source_size);

        // the flat image's own header too: a cook from before a scene format change
        byte_reader_t flat_in{flat};
        const scene_header_t flat_header = flat_in.read<scene_header_t>();
        if (!ok || !in.ok || in.remaining() != 0 || !flat_in.ok || flat_header.magic != TAU_SCENE_MAGIC ||
            flat_header.version != TAU_SCENE_VERSION)
        {
            TAU_LOG_ERROR("PREFAB", "Not a prefab of this engine version, recook: {}", path);
            return std::nullopt;
        }

        prefab_t prefab;
        prefab.flat.assign(flat.begin(), flat.end());
        if (assets::keeps_sources())
        {
            prefab.source = nlohmann::json::from_cbor(source, true, false);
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
    std::vector<u8> encode_prefab(std::span<const prefab_ref_t> assets, std::span<const prefab_ref_t> nested,
                                  std::span<const u8> flat, const nlohmann::json& source)
    {
        const std::vector<u8> cbor = nlohmann::json::to_cbor(source);
        byte_writer_t out;

        prefab_header_t header;
        header.asset_count = static_cast<u32>(assets.size());
        header.nested_count = static_cast<u32>(nested.size());
        header.flat_size = static_cast<u32>(flat.size());
        header.source_size = static_cast<u32>(cbor.size());
        out.write(header);

        for (const prefab_ref_t& ref : assets)
        {
            out.write(ref.type_id);
            out.write(ref.guid);
            out.str(ref.path);
        }
        for (const prefab_ref_t& ref : nested)
        {
            out.write(ref.guid);
            out.str(ref.path);
        }
        out.put(flat);
        out.put(cbor);
        return std::move(out.data);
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
