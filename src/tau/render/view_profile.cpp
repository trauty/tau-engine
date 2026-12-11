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
        enumeration<exposure_mode_e>(ctx);
        enumeration<tonemap_e>(ctx)
            .tooltip<tonemap_e::ACES>("The Narkowicz fit, per channel")
            .tooltip<tonemap_e::AGX>("Blender's, hue-preserving towards white")
            .tooltip<tonemap_e::PBR_NEUTRAL>("Khronos PBR Neutral: base colours kept up to the highlights");

        structure<view_exposure_t>(ctx, "Exposure")
            .tooltip("The renderer's pre-exposure")
            .field<&view_exposure_t::mode>()
            .field<&view_exposure_t::ev100>("EV100")
            .step(0.1)
            .unit(units::EV)
            .tooltip("EV at ISO 100: manual, and where auto starts after a cut or a load")
            .field<&view_exposure_t::compensation>()
            .step(0.1)
            .unit(units::EV)
            .tooltip("On top of either mode")
            .field<&view_exposure_t::min_ev100>("Min EV100")
            .step(0.1)
            .unit(units::EV)
            .tooltip("The metered EV100 is clamped into this range")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::max_ev100>("Max EV100")
            .step(0.1)
            .unit(units::EV)
            .visible_if<&is_auto>()
            .field<&view_exposure_t::meter_low>()
            .range(0.0, 100.0)
            .unit(units::PERCENT)
            .tooltip("The mean of this band of the luminance histogram, in percent of the pixels")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::meter_high>()
            .range(0.0, 100.0)
            .unit(units::PERCENT)
            .visible_if<&is_auto>()
            .field<&view_exposure_t::adapt_to_bright>()
            .min(0.0)
            .unit(units::PER_SECOND)
            .tooltip("Towards a brighter scene")
            .visible_if<&is_auto>()
            .field<&view_exposure_t::adapt_to_dark>()
            .min(0.0)
            .unit(units::PER_SECOND)
            .tooltip("Towards a darker scene")
            .visible_if<&is_auto>();

        structure<view_grade_t>(ctx, "Grade")
            .tooltip("Around the tonemap: on the scene's light first, then on the encoded signal")
            .field<&view_grade_t::white_balance>()
            .range(1000.0, 40000.0)
            .logarithmic()
            .unit(units::KELVIN)
            .tooltip("The colour temperature that renders white")
            .field<&view_grade_t::tint>()
            .tooltip("Green (-) to magenta (+) on top of the white balance")
            .field<&view_grade_t::contrast>()
            .min(0.0)
            .tooltip("A power around middle grey (0.18)")
            .field<&view_grade_t::saturation>()
            .min(0.0)
            .field<&view_grade_t::lift>()
            .tooltip("Encoded: gain x (x + lift x (1 - x)), then ^ (1 / gamma)")
            .field<&view_grade_t::gamma>()
            .min(0.01)
            .field<&view_grade_t::gain>()
            .min(0.0);

        structure<view_lut_t>(ctx, "LUT")
            .tooltip("A .cube grade on the encoded signal after lift / gamma / gain; volumes crossfade two")
            .field<&view_lut_t::asset>("LUT")
            .field<&view_lut_t::contribution>()
            .range(0.0, 1.0)
            .visible_if<&has_lut>();

        structure<view_vignette_t>(ctx, "Vignette")
            .field<&view_vignette_t::strength>()
            .min(0.0)
            .tooltip("0: off")
            .field<&view_vignette_t::radius>()
            .min(0.0)
            .visible_if<&has_vignette>();

        data_type<view_profile_t>(ctx, "View Profile")
            .partial()
            .field<&view_profile_t::exposure>()
            .field<&view_profile_t::tonemap>()
            .field<&view_profile_t::grade>()
            .field<&view_profile_t::lut>()
            .field<&view_profile_t::vignette>()
            .field<&view_profile_t::grain>()
            .min(0.0)
            .tooltip("0: off");

        serialization::register_field_moves<view_profile_t>(FLAT_PROFILE);
    }
} // namespace tau::reflection
