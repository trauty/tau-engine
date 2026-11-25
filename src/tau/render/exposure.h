#pragma once

#include "tau/defines.h"
#include "tau/render/view_profile.h"

// a view's pre-exposure: every lit target holds radiance x exposure, so daylight and night fit half floats;
// history readers rescale by current / previous
namespace tau::renderer::exposure
{
    struct view_exposure_t
    {
        f32 current = 1.0f;
        f32 previous = 1.0f;
    };

    // manual: 2^compensation / (1.2 x 2^EV100), the saturation based sensitivity; auto takes the same until the
    // histogram measures the scene (part 6.6)
    TAU_ENGINE_API f32 from_profile(const view_profile_t& profile);

    // once per view and frame; reset (a load, a cut): previous = current
    view_exposure_t update(u32_t view_hash, const view_profile_t& profile, bool reset);

    // > 0: every view's multiplier, whatever its profile (the reference diffs' 1 / k); 0: off
    TAU_ENGINE_API void set_override(f32 multiplier);
} // namespace tau::renderer::exposure
