#include "exposure.h"

#include "tau/containers/flat_map.h"

#include <cmath>

namespace tau::renderer::exposure
{
    namespace
    {
        flat_map_t<f32> g_last;
        f32 g_override = 0.0f;
    } // namespace

    f32 from_profile(const view_profile_t& profile)
    { return std::exp2(profile.compensation) / (1.2f * std::exp2(profile.ev100)); }

    view_exposure_t update(u32_t view_hash, const view_profile_t& profile, bool reset)
    {
        view_exposure_t out;
        out.current = g_override > 0.0f ? g_override : from_profile(profile);
        f32& last = g_last[view_hash];
        out.previous = reset || last <= 0.0f ? out.current : last;
        last = out.current;
        return out;
    }

    void set_override(f32 multiplier) { g_override = multiplier; }
} // namespace tau::renderer::exposure
