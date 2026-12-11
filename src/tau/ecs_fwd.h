#pragma once

#include "tau/defines.h"

#include <entt/entity/entity.hpp>
#include <entt/entity/fwd.hpp>

namespace tau::ecs
{
    using entity_t = entt::entity;
    using registry_t = entt::registry;
    constexpr entity_t NULL_ENTITY = entt::null;
} // namespace tau::ecs