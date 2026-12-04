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

    // where a local light's scattering in fog is evaluated
    enum class light_volumetric_e : u8_t
    {
        // the froxel grid: cheap, cells of 12-16 px far off (soft cone tips)
        GRID,
        // along each pixel's ray through its cone or sphere, shadowed: sharp at any distance, costs per covered pixel
        PER_PIXEL,
    };

    // one component for every light, so a type change is a field change; faces its -Z
    // physical units: the directional light in lux, every other light in lumens
    // (a spot's cone only masks: I = lumens / 4 pi)
    struct TAU_ENGINE_API light_t
    {
        light_type_e type = light_type_e::POINT;
        // multiplies, not normalised
        vec3 color = {1.0f, 1.0f, 1.0f};
        // lux for the directional light, lumen otherwise
        f32 intensity = 800.0f;
        f32 range = 10.0f;
        // degrees, spot only
        f32 inner_angle = 30.0f;
        f32 outer_angle = 45.0f;
        // rect: width, height; tube: length, radius
        vec2 size = {1.0f, 1.0f};
        // metres, point/spot: the emitting sphere (shadow penumbrae)
        f32 radius = 0.075f;
        // degrees, directional light only: its disc (penumbrae)
        f32 angular_diameter = 0.54f;
        light_shadows_e shadows = light_shadows_e::ON;
        // scales its scattering in fog
        f32 volumetric = 1.0f;
        light_volumetric_e volumetric_mode = light_volumetric_e::GRID;
    };
} // namespace tau
