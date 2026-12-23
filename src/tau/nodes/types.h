#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau::nodes
{
    // what goes along a link
    enum class type_e : u8
    {
        // as wide as the widest linked to the node (maths)
        ANY,
        FLOAT,
        FLOAT2,
        FLOAT3,
        FLOAT4,
        INT,
        UINT,
        BOOL,
        TEXTURE,
        CURVE,
        GRADIENT,
        // no value: what happens there makes something happen here
        EVENT,
    };

    // how many numbers, 0: none
    TAU_ENGINE_API u32 width(type_e type);
    TAU_ENGINE_API type_e floats(u32 count);
    // in Slang
    TAU_ENGINE_API const char* name_of(type_e type);
    // whether a link may carry it there: a number to every width, a colour and a vector to each other
    TAU_ENGINE_API bool fits(type_e from, type_e to);
    // as a shader would, of types that fit
    TAU_ENGINE_API vec4 converted(vec4 v, type_e from, type_e to);
} // namespace tau::nodes
