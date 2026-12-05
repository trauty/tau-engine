#include "tau/render/view_profile.h"

#include "tau/assets/data.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool has_vignette(const view_profile_t& p) { return p.vignette > 0.0f; }
        bool is_auto(const view_profile_t& p) { return p.exposure_mode == exposure_mode_e::AUTO; }
    } // namespace

    void reflect_view_profile(ctx_t& ctx)
    {
        enumeration<exposure_mode_e>(ctx, "Exposure Mode");
        enumeration<tonemap_e>(ctx, "Tonemap");

        data_type<view_profile_t>(ctx, "View Profile")
            .partial()
            .field<&view_profile_t::exposure_mode>("Exposure")
            .field<&view_profile_t::ev100>("EV100")
            .field<&view_profile_t::compensation>("Compensation (EV)")
            .field<&view_profile_t::auto_min_ev100>("Auto Min EV100")
            .visible_if<&is_auto>()
            .field<&view_profile_t::auto_max_ev100>("Auto Max EV100")
            .visible_if<&is_auto>()
            .field<&view_profile_t::meter_low>("Meter Low (%)")
            .visible_if<&is_auto>()
            .field<&view_profile_t::meter_high>("Meter High (%)")
            .visible_if<&is_auto>()
            .field<&view_profile_t::adapt_to_bright>("Adapt To Bright (1/s)")
            .visible_if<&is_auto>()
            .field<&view_profile_t::adapt_to_dark>("Adapt To Dark (1/s)")
            .visible_if<&is_auto>()
            .field<&view_profile_t::tonemap>("Tonemap")
            .field<&view_profile_t::white_balance>("White Balance (K)")
            .field<&view_profile_t::tint>("Tint")
            .field<&view_profile_t::contrast>("Contrast")
            .field<&view_profile_t::saturation>("Saturation")
            .field<&view_profile_t::lift>("Lift")
            .field<&view_profile_t::gamma>("Gamma")
            .field<&view_profile_t::gain>("Gain")
            .field<&view_profile_t::vignette>("Vignette")
            .field<&view_profile_t::vignette_radius>("Vignette Radius")
            .visible_if<&has_vignette>()
            .field<&view_profile_t::grain>("Grain");
    }
} // namespace tau::reflection
