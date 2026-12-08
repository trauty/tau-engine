#include "prefab.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/serialization.h"

#include <vector>

namespace tau
{
    std::optional<prefab_t> asset_loader_t<prefab_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        nlohmann::json data = nlohmann::json::from_cbor(bytes, true, false);
        if (data.is_discarded() || !serialization::check_entities(data, path) ||
            !data.value("entities", nlohmann::json{}).is_array())
        {
            TAU_LOG_ERROR("PREFAB", "Not a prefab, recook: {}", path);
            return std::nullopt;
        }

        return prefab_t{std::move(data)};
    }
} // namespace tau
