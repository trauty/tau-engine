#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

namespace tau::animation_system
{
    void play(ecs::registry_t& reg, f32 dt);
    void before_transforms(ecs::registry_t& reg);
    void after_transforms(ecs::registry_t& reg);
} // namespace tau::animation_system
