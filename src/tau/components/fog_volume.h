#pragma once

#include "tau/defines.h"
#include "tau/math.h"

namespace tau
{
    enum class fog_shape_e : u8
    {
        BOX,
        ELLIPSOID,
    };

    enum class fog_mode_e : u8
    {
        ANALYTIC,
        DENSE,
    };

    // analytic volumes are seen through the froxels around the main view (past their far end analytically), dense ones
    // are ray-marched per pixel
    struct TAU_ENGINE_API fog_volume_t
    {
        fog_shape_e shape = fog_shape_e::BOX;
        fog_mode_e mode = fog_mode_e::ANALYTIC;
        // per metre
        f32 density = 0.1f;
        vec3 albedo = {0.9f, 0.9f, 0.9f};
        // nits per metre
        f32 emission = 0.0f;
        vec3 emission_color = {1.0f, 1.0f, 1.0f};
        f32 anisotropy = 0.0f;
        f32 edge = 0.2f;
        // per metre
        f32 noise_frequency = 0.0f;
        f32 noise_amount = 0.0f;

        // dense only, metres
        f32 voxel_size = 0.25f;
        u32 octaves = 4;
        f32 coverage = 0.6f;
        f32 detail = 0.3f;
        f32 height_gradient = 0.0f;
        // metres per second
        vec3 wind = {0.0f, 0.0f, 0.0f};
        f32 evolution = 0.0f;
    };
} // namespace tau
