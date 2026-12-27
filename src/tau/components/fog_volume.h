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
        SIMULATED,
    };

    // analytic volumes are seen through the froxels around the main view (past their far end analytically), dense and
    // simulated ones are ray-marched per pixel. A simulated one starts empty: fog_source_t fills it, its fog sinks,
    // runs along what is drawn there and pools, force_field_t stirs it (render/fog_sim.h)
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

        // dense and simulated, metres
        f32 voxel_size = 0.25f;
        u32 octaves = 4;
        f32 coverage = 0.6f;
        f32 detail = 0.3f;
        f32 height_gradient = 0.0f;
        // metres per second
        vec3 wind = {0.0f, 0.0f, 0.0f};
        f32 evolution = 0.0f;

        // simulated only: metres, the cells it moves in
        f32 cell_size = 0.25f;
        // metres per second^2 of full fog in air, < 0: it rises
        f32 weight = 1.5f;
        // per second
        f32 friction = 0.3f;
        // how much of the force fields' air it takes on per metre of it that passes
        f32 drag = 1.2f;
        // seconds until a third is left, 0: never
        f32 fade_time = 60.0f;
        // seconds it has run already when the scene starts
        f32 prewarm = 0.0f;
    };

    // gives fog to the simulated fog volumes its shape reaches into: the entity's box (the unit cube scaled by the
    // transform) or the ellipsoid inside it
    struct TAU_ENGINE_API fog_source_t
    {
        fog_shape_e shape = fog_shape_e::ELLIPSOID;
        // cubic metres of full fog a second, whatever its size; < 0: takes as much away where the fog is full
        f32 amount = 1.0f;
        // the share of the shape's radius it fades in over from its surface
        f32 edge = 0.5f;
    };
} // namespace tau
