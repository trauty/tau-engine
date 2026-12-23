#include "tau/nodes/types.h"

#include <algorithm>
#include <cmath>

namespace tau::nodes
{
    u32 width(type_e type)
    {
        switch (type)
        {
        case type_e::FLOAT2: return 2;
        case type_e::FLOAT3: return 3;
        case type_e::FLOAT4: return 4;
        case type_e::TEXTURE:
        case type_e::CURVE:
        case type_e::GRADIENT:
        case type_e::EVENT: return 0;
        default: return 1;
        }
    }

    type_e floats(u32 count)
    {
        constexpr type_e OF[] = {type_e::FLOAT, type_e::FLOAT2, type_e::FLOAT3, type_e::FLOAT4};
        return OF[std::clamp(count, 1u, 4u) - 1];
    }

    const char* name_of(type_e type)
    {
        switch (type)
        {
        case type_e::FLOAT: return "float";
        case type_e::FLOAT2: return "float2";
        case type_e::FLOAT3: return "float3";
        case type_e::FLOAT4: return "float4";
        case type_e::INT: return "int";
        case type_e::UINT: return "uint";
        case type_e::BOOL: return "bool";
        case type_e::TEXTURE: return "texture";
        case type_e::CURVE: return "Curve";
        case type_e::GRADIENT: return "Gradient";
        case type_e::EVENT: return "event";
        default: return "?";
        }
    }

    bool fits(type_e from, type_e to)
    {
        if (from == to) { return true; }
        const u32 a = width(from);
        const u32 b = width(to);
        if (a == 0 || b == 0) { return false; }
        return a == 1 || a == b || (a == 3 && b == 4) || (a == 4 && b == 3);
    }

    vec4 converted(vec4 v, type_e from, type_e to)
    {
        if (from == to) { return v; }
        const u32 a = width(from);
        const u32 b = width(to);
        if (a == 1 && b > 1) { return {v.x, v.x, v.x, v.x}; }
        if (a == 3 && b == 4) { return {v.xyz(), 1.0f}; }
        switch (to)
        {
        case type_e::BOOL: return {v.x != 0.0f ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
        case type_e::INT: return {std::trunc(v.x), 0.0f, 0.0f, 0.0f};
        case type_e::UINT: return {std::max(std::trunc(v.x), 0.0f), 0.0f, 0.0f, 0.0f};
        default: return v;
        }
    }
} // namespace tau::nodes
