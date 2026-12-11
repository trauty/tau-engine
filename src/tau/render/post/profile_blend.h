#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/view_profile.h"

namespace tau::renderer
{
    struct render_scene_t;
    struct scene_profile_volume_t;
} // namespace tau::renderer

// a full view's profile: its base (the camera's, or the editor's with post off) and the scene's profile volumes at the
// view's position, in priority order. Floats and vectors lerp (EVs in EV), everything else switches at weight 0.5; only
// the fields a volume's profile asset sets. Recomputed when the view moved or the base, a volume or a profile changed
namespace tau::renderer::profile_blend
{
    // the reference holds until the frame's end (other views resolved meanwhile)
    const view_profile_t& resolve(u32_t view_hash, const view_profile_t& base, const render_scene_t* scene,
                                  const vec3& position);

    // the LUTs the view's grade crossfades: the base's at 1, each volume that sets one fading those before it by
    // 1 - its weight; the two heaviest, their amounts times the blended contribution (0: unused). As of resolve
    struct lut_mix_t
    {
        asset_t<lut_t> lut[2];
        f32 amount[2] = {0.0f, 0.0f};

        bool operator==(const lut_mix_t&) const = default;
    };
    const lut_mix_t& lut_mix(u32_t view_hash);
    void shutdown();

    // 1 inside the box, falling to 0 over the blend distance (metres) outside it; global: 1
    f32 influence(const scene_profile_volume_t& volume, const vec3& point);
} // namespace tau::renderer::profile_blend
