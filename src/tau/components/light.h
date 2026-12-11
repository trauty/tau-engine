#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    enum class light_type_e : u8_t
    {
        DIRECTIONAL,
        POINT,
        SPOT,
        RECT,
        TUBE,
    };

    enum class light_shadows_e : u8_t
    {
        OFF,
        ON,
    };

    enum class light_volumetric_e : u8_t
    {
        GRID,
        PER_PIXEL,
    };

    // one component for every light, so a type change is a field change
    struct TAU_ENGINE_API light_t
    {
        light_type_e type = light_type_e::POINT;
        vec3 color = {1.0f, 1.0f, 1.0f};
        // lux for the directional light, lumens otherwise
        f32 intensity = 800.0f;
        f32 range = 10.0f;
        // degrees
        f32 inner_angle = 30.0f;
        f32 outer_angle = 45.0f;
        vec2 size = {1.0f, 1.0f};
        f32 radius = 0.075f;
        // degrees
        f32 angular_diameter = 0.54f;
        light_shadows_e shadows = light_shadows_e::ON;
        f32 volumetric = 1.0f;
        light_volumetric_e volumetric_mode = light_volumetric_e::GRID;
    };
} // namespace tau
