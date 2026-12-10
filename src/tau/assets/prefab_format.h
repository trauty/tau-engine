#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32_t TAU_PREFAB_MAGIC = 0x42465054; // "TPFB"
    constexpr u32_t TAU_PREFAB_VERSION = 1;

    // then asset_count refs (u64 type id, u64 guid, str path), nested_count prefabs (u64 guid, str path), flat_size
    // bytes of a .tauscene image, source_size bytes of CBOR
    struct prefab_header_t
    {
        u32_t magic = TAU_PREFAB_MAGIC;
        u32_t version = TAU_PREFAB_VERSION;
        u32_t asset_count = 0;
        u32_t nested_count = 0;
        u32_t flat_size = 0;
        u32_t source_size = 0;
    };
} // namespace tau
