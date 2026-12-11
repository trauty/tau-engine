#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

namespace tau
{
    struct material_t;

    enum class decal_receive_e : u8_t
    {
        STATIC,
        DYNAMIC,
        ALL,
    };

    // projects along its box's -Z
    struct TAU_ENGINE_API decal_t
    {
        asset_t<material_t> material;
        f32 opacity = 1.0f;
        // a cosine
        f32 angle_fade = 0.1f;
        f32 end_fade = 4.0f;
        decal_receive_e receive = decal_receive_e::STATIC;
        i32_t layer = 0;
        bool emits_light = true;
        // metres, 0: auto
        f32 light_range = 0.0f;
    };
} // namespace tau
