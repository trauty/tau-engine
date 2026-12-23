#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/graph.h"

#include <string>
#include <vector>

namespace tau
{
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
    // ([ParticleNode], tau_particle.slang). A link from a step of another one's Start Others to its "started_by": that
    // one's particles bear them, on the GPU: burst at a hit or a death, rate a second from each living one; interval,
    // delay and duration are for the others only
    struct TAU_ENGINE_API particle_emitter_t
    {
        // its own in the effect, never 0, unlike every node's too: links to it set rate .. duration, by values that are
        // the same for all its particles
        u32 id = 0;
        // on the canvas
        vec2 at;
        // for the inspector's list
        std::string name;
        // born a second
        f32 rate = 20.0f;
        // at once as it starts, and again every interval (seconds, 0: only then)
        u32 burst = 0;
        f32 interval = 0.0f;
        // started by hits: the first so many of a particle, at most 63. Room is kept for all of them
        u32 hits = 3;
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
        // after the engine moved the particle: when it starts those of other emitters
        std::vector<nodes::node_t> start_others;
        std::vector<nodes::node_t> look;
        // each pixel of a sprite, after its texture; none: that is it. While one with such steps plays, all sprites are
        // drawn by the shader that has everyone's
        std::vector<nodes::node_t> pixel;
    };

    struct particle_effect_t;

    // another effect played along
    struct TAU_ENGINE_API particle_child_t
    {
        // as an emitter's: links to it set the effect's exposed values by their names
        u32 id = 0;
        vec2 at;
        std::string name;
        data_ref_t<particle_effect_t> effect;
        // its place in this one's
        vec3 offset;
        // degrees
        vec3 rotation;
        // of sizes, distances and speeds
        f32 scale = 1.0f;
        // of its emitters' rates and bursts
        f32 amount = 1.0f;
        // seconds from this one's start
        f32 delay = 0.0f;
        // its exposed values, where nothing is linked to them
        std::vector<nodes::value_t> values;
    };

    // emitters that play together: a data asset, played by a particle_source_t or particles::burst
    struct TAU_ENGINE_API particle_effect_t
    {
        // the exposed values: a source, a burst or an effect around it sets them by name
        std::vector<nodes::input_t> inputs;
        std::vector<particle_emitter_t> emitters;
        std::vector<particle_child_t> effects;
        // values for the inputs of steps, emitters, effects and of each other
        std::vector<nodes::node_t> nodes;
        std::vector<nodes::link_t> links;
        // of emitters, effects, nodes and exposed values
        std::vector<nodes::group_t> groups;
    };
} // namespace tau
