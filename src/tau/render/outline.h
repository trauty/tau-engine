#pragma once

#include "tau/defines.h"

#include <span>

namespace tau { struct world_t; }

// the editor's selection outline on the primary view (outline.slang): visible edges from the visibility buffer, edges
// behind geometry dimmed
namespace tau::renderer::outline
{
    void init();
    void shutdown();

    // this frame's outlined instance slots of the world's scene (selection colour, highlight colour); after the
    // scene's sync, before render()
    TAU_ENGINE_API void submit(world_t& world, std::span<const u32_t> selected, std::span<const u32_t> highlighted);
} // namespace tau::renderer::outline
