#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

#include <entt/core/type_info.hpp>
#include <entt/entity/registry.hpp>
#include <entt/entity/view.hpp>

namespace tau::ecs
{
    TAU_ENGINE_API inline u32 get_entity_id(entity_t entity) { return static_cast<u32>(entt::to_integral(entity)); }
} // namespace tau::ecs