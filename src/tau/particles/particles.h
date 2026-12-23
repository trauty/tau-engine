#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/graph.h"
#include "tau/particles/effect.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau
{
    struct particle_source_t;
    struct world_t;
} // namespace tau

// sprites simulated on the GPU, in Play and by the game's clock; nothing comes back from them (no collisions with
// physics, no events for the game)
namespace tau::particles
{
    // the cooked shader of the effects' steps of Pixel: after the cooked trees are mounted (render/classes.h), and when
    // a cook changed it
    TAU_ENGINE_API void load();

    struct burst_desc_t
    {
        vec3 at;
        // the emitters' +y: a hit's normal
        vec3 up = {0.0f, 1.0f, 0.0f};
        // what they start with on top, metres per second: the thing's that was hit; the graph's Source Motion
        vec3 velocity;
        // of sizes, distances and speeds
        f32 scale = 1.0f;
        // of the emitters' bursts and rates
        f32 amount = 1.0f;
        // the effect's exposed values by name: {{"heat", 0.7f}}; the effect's own for all others
        std::vector<nodes::value_t> values;
    };

    // the effect once at a place, on its own from then on: the emitters' bursts, and the rate of those with a duration.
    // One not loaded yet shows nothing
    TAU_ENGINE_API void burst(world_t& world, data_ref_t<particle_effect_t> effect, const burst_desc_t& desc);

    // one of the effect's exposed values, for this source from the next frame on: a number, vec2, vec3, vec4 (a
    // colour), texture, curve_t or gradient_t
    TAU_ENGINE_API void set(particle_source_t& source, nodes::value_t value);
    template <typename T>
    void set(particle_source_t& source, std::string_view name, T&& value)
    { set(source, nodes::value_t(std::string(name), std::forward<T>(value))); }

    struct stats_t
    {
        // slots of living particles (whole blocks of them), those the GPU holds
        u32 alive = 0;
        // room for those that others start: how many live there only the GPU knows
        u32 started = 0;
        u32 slots = 0;
        u32 rings = 0;
        // sources and bursts that may still bear some
        u32 playing = 0;
    };
    TAU_ENGINE_API stats_t stats(const world_t& world);
} // namespace tau::particles
