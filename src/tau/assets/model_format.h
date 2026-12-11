#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_MODEL_MAGIC = 0x4c444d54; // "TMDL"
    constexpr u32 TAU_MODEL_VERSION = 1;

    struct model_header_t
    {
        u32 magic = TAU_MODEL_MAGIC;
        u32 version = TAU_MODEL_VERSION;
        u32 sub_asset_count = 0;
    };

    struct model_sub_asset_record_t
    {
        u64 type_id = 0;
        u64 guid = 0;
        u32 name_length = 0;
        u32 _pad = 0;
    };
} // namespace tau
