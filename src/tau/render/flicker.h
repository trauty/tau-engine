#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/rhi/shader_shared.h"

#include <vector>

namespace tau { struct world_t; }

namespace tau::renderer { struct render_scene_t; }

// a scene's flicker_t into the light and instance rows: how bright the lamp is now for the screen, how bright on the
// average for everything that keeps light over frames (the GI, the reflection probes) or ranks lights by it. The
// average stands still, so nothing starts over because a lamp flickers
namespace tau::renderer::flicker
{
    struct lamps_t
    {
        // the last sync's: the instance slots with dim bytes (sorted), the lights
        std::vector<u32> slots;
        std::vector<ecs::entity_t> lights;
        // reused
        std::vector<u32> before;
        std::vector<ecs::entity_t> stack;
    };

    // after the renderers and the plants, before the lights
    void sync(render_scene_t& s, const world_t& world);
    // a load: the slots are given out anew
    void clear(render_scene_t& s);

    // Instance.flags' (tau_glow.slang)
    inline f32 steady_glow(u32 flags)
    { return 1.0f - static_cast<f32>(flags >> TAU_INSTANCE_STEADY_DIM_SHIFT) / 255.0f; }
} // namespace tau::renderer::flicker
