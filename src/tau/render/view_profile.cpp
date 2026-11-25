#include "tau/render/view_profile.h"

#include "tau/assets/data.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool has_vignette(const view_profile_t& p) { return p.vignette > 0.0f; }
    } // namespace

    void reflect_view_profile(ctx_t& ctx)
    {
        enumeration<exposure_mode_e>(ctx, "Exposure Mode");
        enumeration<tonemap_e>(ctx, "Tonemap");

        data_type<view_profile_t>(ctx, "View Profile")
            .partial()
            .field<&view_profile_t::exposure_mode>("Exposure")
            // auto exposes with it too until the histogram (part 6.6)
            .field<&view_profile_t::ev100>("EV100")
            .field<&view_profile_t::compensation>("Compensation (EV)")
            .field<&view_profile_t::tonemap>("Tonemap")
            .field<&view_profile_t::contrast>("Contrast")
            .field<&view_profile_t::saturation>("Saturation")
            .field<&view_profile_t::vignette>("Vignette")
            .field<&view_profile_t::vignette_radius>("Vignette Radius")
            .visible_if<&has_vignette>()
            .field<&view_profile_t::grain>("Grain");
    }
} // namespace tau::reflection
