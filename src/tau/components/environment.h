#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

namespace tau
{
    struct texture_t;

    struct TAU_ENGINE_API environment_t
    {
        vec3 sky_color = {0.55f, 0.7f, 1.0f};
        // nits
        f32 sky_intensity = 8000.0f;
        asset_t<texture_t> sky_texture;
        // degrees
        f32 sky_rotation = 0.0f;
        // metres
        f32 shadow_distance = 150.0f;
        f32 probe_spacing = 1.0f;
        // per metre
        f32 fog_density = 0.0f;
        f32 fog_falloff = 0.2f;
        // metres
        f32 fog_base_height = 0.0f;
        vec3 fog_albedo = {0.9f, 0.9f, 0.9f};
        f32 fog_anisotropy = 0.5f;
        // nits per metre
        f32 fog_emission = 0.0f;
        vec3 fog_emission_color = {1.0f, 1.0f, 1.0f};
        // metres
        f32 fog_distance = 128.0f;
        ecs::entity_t dir_light = ecs::NULL_ENTITY;
    };
} // namespace tau
