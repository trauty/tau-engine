#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

namespace tau
{
    struct texture_t;

    // the scene's sky and sun choice; the first one in a scene counts, none: these defaults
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
        // metres the sun's cascades reach, x the preset's distance scale
        f32 shadow_distance = 150.0f;
        // metres between the GI's finest probes, x the preset's spacing scale; each coarser cascade doubles it
        f32 probe_spacing = 1.0f;
        // a sun light; none: the brightest sun
        ecs::entity_t sun = ecs::NULL_ENTITY;
    };
} // namespace tau
