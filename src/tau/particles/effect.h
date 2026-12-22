#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <string>
#include <vector>

namespace tau
{
    struct material_t;

    enum class particle_light_e : u8
    {
        // only its emission is seen: sparks, embers
        NONE,
        // the light around it, the same on all of it: dust, splashes
        FLAT,
        // brighter on the side it comes from: smoke, clouds
        ROUND,
    };

    // particles of one kind; its material names a [ParticleClass] (engine://assets/shaders/sprites.slang, or a
    // project's own, tau_particle.slang) and holds its parameters
    struct TAU_ENGINE_API particle_emitter_t
    {
        // for the inspector's list
        std::string name;
        asset_t<material_t> material;
        // born a second
        f32 rate = 20.0f;
        // at once as it starts, and again every interval (seconds, 0: only then)
        u32 burst = 0;
        f32 interval = 0.0f;
        // seconds; a particle's own is up to lifetime_random of it shorter
        f32 lifetime = 2.0f;
        f32 lifetime_random = 0.0f;
        // seconds from the effect's start, and from then on (0: as long as its source plays)
        f32 delay = 0.0f;
        f32 duration = 0.0f;
        // they move along with the source; off: born there, then on their own
        bool local = false;
        particle_light_e light = particle_light_e::ROUND;
        // large ROUND ones stay sharp (an explosion's detail) instead of drawing at half resolution
        // (graphics.particles.half_resolution)
        bool full_resolution = false;
    };

    // emitters that play together: a data asset, played by a particle_source_t or particles::burst
    struct TAU_ENGINE_API particle_effect_t
    { std::vector<particle_emitter_t> emitters; };
} // namespace tau
