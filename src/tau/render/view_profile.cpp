#include "tau/render/view_profile.h"

#include "tau/assets/data.h"
#include "tau/assets/lut.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"
#include "tau/serialization.h"

namespace tau::reflection
{
    namespace
    {
        bool is_auto(const view_exposure_t& e) { return e.mode == exposure_mode_e::AUTO; }
        bool has_lut(const view_lut_t& l) { return l.asset.is_valid(); }
        bool has_vignette(const view_vignette_t& v) { return v.strength > 0.0f; }

        // the profile before its fields were grouped (P11.2): flat keys read into their groups
        constexpr serialization::field_move_t FLAT_PROFILE[] = {
            {"exposure_mode",    "exposure", "mode"           },
            {"ev100",            "exposure", "ev100"          },
            {"compensation",     "exposure", "compensation"   },
            {"auto_min_ev100",   "exposure", "min_ev100"      },
            {"auto_max_ev100",   "exposure", "max_ev100"      },
            {"meter_low",        "exposure", "meter_low"      },
            {"meter_high",       "exposure", "meter_high"     },
            {"adapt_to_bright",  "exposure", "adapt_to_bright"},
            {"adapt_to_dark",    "exposure", "adapt_to_dark"  },
            {"white_balance",    "grade",    "white_balance"  },
            {"tint",             "grade",    "tint"           },
            {"contrast",         "grade",    "contrast"       },
            {"saturation",       "grade",    "saturation"     },
            {"lift",             "grade",    "lift"           },
            {"gamma",            "grade",    "gamma"          },
            {"gain",             "grade",    "gain"           },
            {"lut",              "lut",      "asset"          },
            {"lut_contribution", "lut",      "contribution"   },
            {"vignette",         "vignette", "strength"       },
            {"vignette_radius",  "vignette", "radius"         },
        };
    } // namespace

    void reflect_view_profile(ctx_t& ctx)
    {
        enumeration<exposure_mode_e>(ctx, "Exposure Mode");
        enumeration<tonemap_e>(ctx, "Tonemap");

        structure<view_exposure_t>(ctx, "Exposure")
            .field<&view_exposure_t::mode>("Mode")
            .field<&view_exposure_t::ev100>("EV100")
            .field<&view_exposure_t::compensation>("Compensation (EV)")
            .field<&view_exposure_t::min_ev100>("Min EV100")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::max_ev100>("Max EV100")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::meter_low>("Meter Low (%)")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::meter_high>("Meter High (%)")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::adapt_to_bright>("Adapt To Bright (1/s)")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::adapt_to_dark>("Adapt To Dark (1/s)")
            .visible_if<&is_auto>();

        structure<view_grade_t>(ctx, "Grade")
            .field<&view_grade_t::white_balance>("White Balance (K)")
            .field<&view_grade_t::tint>("Tint")
            .field<&view_grade_t::contrast>("Contrast")
            .field<&view_grade_t::saturation>("Saturation")
            .field<&view_grade_t::lift>("Lift")
            .field<&view_grade_t::gamma>("Gamma")
            .field<&view_grade_t::gain>("Gain");

        structure<view_lut_t>(ctx, "LUT")
            .field<&view_lut_t::asset>("LUT")
            .field<&view_lut_t::contribution>("Contribution")
            .visible_if<&has_lut>();

        structure<view_vignette_t>(ctx, "Vignette")
            .field<&view_vignette_t::strength>("Strength")
            .field<&view_vignette_t::radius>("Radius")
            .visible_if<&has_vignette>();

        data_type<view_profile_t>(ctx, "View Profile")
            .partial()
            .field<&view_profile_t::exposure>("Exposure")
            .field<&view_profile_t::tonemap>("Tonemap")
            .field<&view_profile_t::grade>("Grade")
            .field<&view_profile_t::lut>("LUT")
            .field<&view_profile_t::vignette>("Vignette")
            .field<&view_profile_t::grain>("Grain");

        serialization::register_field_moves<view_profile_t>(FLAT_PROFILE);
    }
} // namespace tau::reflection
