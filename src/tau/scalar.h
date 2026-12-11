#pragma once

#include "tau/defines.h"

namespace tau
{
    enum class scalar_e : u8
    {
        NONE,
        BOOL,
        I8,
        U8,
        I16,
        U16,
        I32,
        U32,
        I64,
        U64,
        F32,
        F64,
    };

    // a plain value's lanes of one scalar
    struct pod_layout_t
    {
        scalar_e scalar = scalar_e::NONE;
        u8 count = 0;
    };

    constexpr u32 scalar_size(scalar_e scalar)
    {
        switch (scalar)
        {
        case scalar_e::NONE: return 0;
        case scalar_e::BOOL:
        case scalar_e::I8:
        case scalar_e::U8: return 1;
        case scalar_e::I16:
        case scalar_e::U16: return 2;
        case scalar_e::I32:
        case scalar_e::U32:
        case scalar_e::F32: return 4;
        case scalar_e::I64:
        case scalar_e::U64:
        case scalar_e::F64: return 8;
        }
        return 0;
    }

    constexpr u32 pod_size(pod_layout_t layout) { return scalar_size(layout.scalar) * layout.count; }
} // namespace tau
