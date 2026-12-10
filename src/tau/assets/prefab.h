#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include "json/json.hpp"
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct TAU_ENGINE_API prefab_t
    {
        static constexpr std::string_view type_key = "prefab";

        nlohmann::json data;
        // its assets and the prefabs it holds: loaded with it, kept while it is
        std::vector<asset_handle_t> refs;
        // new on every load: what a spawn prepared holds while its prefabs keep theirs
        u32_t generation = 0;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<prefab_t>
    {
        static std::optional<prefab_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void deps(const prefab_t& prefab, std::vector<asset_handle_t>& out);
    };
} // namespace tau
