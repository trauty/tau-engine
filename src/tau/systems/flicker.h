#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"

namespace tau
{
    struct flicker_t;
    struct world_t;
} // namespace tau

// how bright flicker_t leaves a lamp, 0-1 of its brightest: a function of time, nothing is kept
namespace tau::flicker_system
{
    // seed: flicker_t::seed, or what tells this lamp from the others
    TAU_ENGINE_API f32 level(const flicker_t& f, f64 seconds, u64 seed);
    // over a long time
    TAU_ENGINE_API f32 average(const flicker_t& f);
    // 0: quicker than bounced light can follow without noise (it sees the average), 1: so slow that it follows
    TAU_ENGINE_API f32 slowness(const flicker_t& f);
    // level, with lighting.flicker of the graphics settings taken off: what the player sees
    TAU_ENGINE_API f32 shown(const flicker_t& f, f64 seconds, u64 seed);
    // shown now, by the nearest one at or above the entity (a hum, a crackle follow it); 1 without one
    TAU_ENGINE_API f32 level(const world_t& world, ecs::entity_t e);

    // the seed of an entity's own; the time its world's lamps go by (it stands still with the game's)
    u64 seed_of(const ecs::registry_t& reg, ecs::entity_t e, const flicker_t& f);
    f64 seconds(const world_t& world);
} // namespace tau::flicker_system
