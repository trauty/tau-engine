#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

namespace tau
{
    struct texture_t;

    // the scene's sky and directional light choice; the first one in a scene counts, none: these defaults
    struct TAU_ENGINE_API environment_t
    {
        // multiplies, not normalised
        vec3 sky_color = {0.55f, 0.7f, 1.0f};
        // nits: the constant sky's radiance; with an HDRI the cosine-weighted mean over the upper hemisphere (the same
        // light on an upward surface)
        f32 sky_intensity = 8000.0f;
        // an HDRI (texture kind hdri) x sky_color x sky_intensity; none: the constant sky
        asset_t<texture_t> sky_texture;
        // degrees about +Y, turning the HDRI like an entity's yaw
        f32 sky_rotation = 0.0f;
        // metres the directional light's cascades reach, x the preset's distance scale
        f32 shadow_distance = 150.0f;
        // metres between the GI's finest probes, x the preset's spacing scale; each coarser cascade doubles it
        f32 probe_spacing = 1.0f;
        // the height fog: extinction per metre at and below fog_base_height, falling off exponentially above; 0: none
        f32 fog_density = 0.0f;
        // per metre above the base
        f32 fog_falloff = 0.2f;
        // metres
        f32 fog_base_height = 0.0f;
        // multiplies: the share of the extinction that scatters
        vec3 fog_albedo = {0.9f, 0.9f, 0.9f};
        // Henyey-Greenstein g, -0.95..0.95: > 0 scatters forward (bright looking towards the directional light)
        f32 fog_anisotropy = 0.5f;
        // nits per metre at fog_density, x fog_emission_color
        f32 fog_emission = 0.0f;
        vec3 fog_emission_color = {1.0f, 1.0f, 1.0f};
        // metres the volumetric fog is resolved to (the froxels' far end), x the preset's far scale; the height fog
        // continues past it analytically, fog volumes end there
        f32 fog_distance = 128.0f;
        // a directional light; none: the brightest one
        ecs::entity_t dir_light = ecs::NULL_ENTITY;
    };
} // namespace tau
