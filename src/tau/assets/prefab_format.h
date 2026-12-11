#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_PREFAB_MAGIC = 0x42465054; // "TPFB"
    constexpr u32 TAU_PREFAB_VERSION = 1;

    // then asset_count refs (u64 type id, u64 guid, str path), nested_count prefabs (u64 guid, str path), flat_size
    // bytes of a .tauscene image, source_size bytes of CBOR
    struct prefab_header_t
    {
        u32 magic = TAU_PREFAB_MAGIC;
        u32 version = TAU_PREFAB_VERSION;
        u32 asset_count = 0;
        u32 nested_count = 0;
        u32 flat_size = 0;
        u32 source_size = 0;
    };
} // namespace tau
