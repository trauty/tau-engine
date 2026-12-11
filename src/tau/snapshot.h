#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <vector>

namespace tau { struct world_t; }

// a world's saved state in memory: what saving keeps, prefab instances expanded with their tags
// for the same session and build of the types only (Play / Stop), the scene file stays the portable form
namespace tau::snapshot
{
    struct snapshot_t
    {
        std::vector<u8> bytes;
        // asset fields index into it, pinned until release()
        std::vector<asset_handle_t> assets;
        u32 entity_count = 0;
        // reflection::generation() at the capture: components are laid out by that build
        u32 generation = 0;
    };

    TAU_ENGINE_API snapshot_t capture(world_t& world);
    // into an empty world, entities keep their guids; after another build of the types only the entities
    TAU_ENGINE_API bool restore(world_t& world, const snapshot_t& snapshot);
    TAU_ENGINE_API void release(snapshot_t& snapshot);
} // namespace tau::snapshot
