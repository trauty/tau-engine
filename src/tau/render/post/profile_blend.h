#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/view_profile.h"

namespace tau::renderer
{
    struct render_scene_t;
    struct scene_volume_t;
} // namespace tau::renderer

// a full view's profile: its base (the camera's, or the editor's with post off) and the scene's profile volumes at the
// view's position, in priority order. Floats and vectors lerp (EVs in EV), everything else switches at weight 0.5; only
// the fields a volume's profile asset sets. Recomputed when the view moved or the base, a volume or a profile changed
namespace tau::renderer::profile_blend
{
    const view_profile_t& resolve(u32_t view_hash, const view_profile_t& base, const render_scene_t* scene,
                                  const vec3& position);
    void shutdown();

    // 1 inside, falling to 0 over the blend distance outside; global: 1
    f32 influence(const scene_volume_t& volume, const vec3& point);

    // blends computed so far, every view (each one a Tracy zone)
    TAU_ENGINE_API u64_t recomputes();
} // namespace tau::renderer::profile_blend
