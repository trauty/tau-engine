#pragma once

#include "tau/reflection.h"
#include "tau/render/settings.h"

#include <optional>
#include <span>

namespace tau { struct world_t; }

namespace tau::editor::panels
{
    // a leaf's change: an edit sets it, a reset un-sets it
    struct override_edit_t
    {
        u32 path = 0;
        bool reset = false;
    };

    // a struct's leaves as overrides over a base, edited in place: set ones (sorted paths) marked with a reset, pinned
    // ones disabled with their --set text; one change per frame
    std::optional<override_edit_t> draw_overrides(world_t& world, reflection::ref_t value, std::span<const u32> set,
                                                  std::span<const renderer::settings::pin_t> pinned = {});
} // namespace tau::editor::panels
