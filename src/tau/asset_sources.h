#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include "json/json.hpp"
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace tau::asset_sources
{
    // .meta beside a foreign source (image, model, shader): its guid and import settings
    // every writer goes through here, so the file keeps one format
    TAU_ENGINE_API std::string meta_path(std::string_view source_path);
    // the object, empty when missing or unreadable
    TAU_ENGINE_API nlohmann::json read_meta(std::string_view source_path);
    TAU_ENGINE_API bool write_meta(std::string_view source_path, const nlohmann::json& meta);

    // guid of a source, made if missing, old .meta beside JSON is folded in
    // 0: a new guid could not be written
    TAU_ENGINE_API asset_guid_t find_or_create_guid(const std::string& source_path);

    TAU_ENGINE_API asset_guid_t guid_for_writing(const std::string& source_path);

    // a copy that took its original's guid gets a new one (a model's parts too); 0: it could not be written
    TAU_ENGINE_API asset_guid_t renew_guid(const std::string& source_path);

    // merges into the map file after dropping entries under replace_prefix
    TAU_ENGINE_API bool write_guid_map(const std::string& output_path,
                                       std::span<const std::pair<std::string, asset_guid_t>> entries,
                                       std::string_view replace_prefix = {});
} // namespace tau::asset_sources
