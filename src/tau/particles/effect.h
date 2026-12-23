#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/graph.h"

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

    // particles of one kind: how they are born, move and look are lists of steps, nodes in the order they run
    // ([ParticleNode], tau_particle.slang); without any its material's [ParticleClass] does all three
    struct TAU_ENGINE_API particle_emitter_t
    {
        // its own in the effect, never 0, unlike every node's too
        u32 id = 0;
        // on the canvas
        vec2 at;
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

        std::vector<nodes::node_t> spawn;
        std::vector<nodes::node_t> update;
        std::vector<nodes::node_t> look;

        bool has_steps() const { return !spawn.empty() || !update.empty() || !look.empty(); }
    };

    // emitters that play together: a data asset, played by a particle_source_t or particles::burst
    struct TAU_ENGINE_API particle_effect_t
    {
        std::vector<particle_emitter_t> emitters;
        // values for the inputs of steps and of each other, whichever emitter's
        std::vector<nodes::node_t> values;
        std::vector<nodes::link_t> links;
    };
} // namespace tau
