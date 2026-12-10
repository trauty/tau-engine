#pragma once

#include "tau/defines.h"

namespace tau
{
    // the entity is turned off, and with it everything below it; saved like a component, set through
    // entity_ref_t::set_enabled
    struct TAU_ENGINE_API disabled_t
    { static constexpr bool ALWAYS_ENABLED = true; };

    // set by the engine: the entity or one above it is turned off
    struct TAU_ENGINE_API disabled_in_hierarchy_t
    { static constexpr bool ALWAYS_ENABLED = true; };
} // namespace tau
