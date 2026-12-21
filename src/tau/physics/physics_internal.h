#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

namespace tau { struct world_t; }

namespace tau::physics::detail
{
    struct state_t;

    // Jolt's allocator, factory and types, per process while anything holds them (worlds, collision assets, cooks)
    void acquire_jolt();
    void release_jolt();

    void create(world_t& world);
    void destroy(world_t& world);

    // each Play starts from the project's layers
    void begin_play(world_t& world);
    // create/refresh bodies, contacts() = last step until step
    void begin_step(world_t& world);
    // transforms in, simulate, transforms and contacts out
    void step(world_t& world, f32 dt);
    void interpolate(world_t& world);
    // the entity's and its subtree's bodies were carried by carry since the last step (entity::teleport)
    void carry(world_t& world, ecs::entity_t entity, const mat4& by);
    void end_frame(world_t& world);
    void stop(world_t& world);
} // namespace tau::physics::detail
