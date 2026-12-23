#include "tau/render/view_profile.h"

#include "tau/assets/data.h"
#include "tau/assets/lut.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool is_auto(const view_exposure_t& e) { return e.mode == exposure_mode_e::AUTO; }
        bool has_lut(const view_lut_t& l) { return l.asset.is_valid(); }
        bool has_bloom(const view_bloom_t& b) { return b.strength > 0.0f; }
        bool has_vignette(const view_vignette_t& v) { return v.strength > 0.0f; }

    } // namespace

    void reflect_view_profile(types_t& types)
    {
        enumeration<exposure_mode_e>(types);
        enumeration<tonemap_e>(types)
            .value<tonemap_e::ACES>(tooltip("The Narkowicz fit, per channel"))
            .value<tonemap_e::AGX>(tooltip("Blender's, hue-preserving towards white"))
            .value<tonemap_e::PBR_NEUTRAL>(tooltip("Khronos PBR Neutral: base colours kept up to the highlights"));

        structure<view_exposure_t>(types, label("Exposure"), tooltip("The renderer's pre-exposure"))
            .field<&view_exposure_t::mode>()
            .field<&view_exposure_t::ev100>(
                label("EV100"), step(0.1), units::EV,
                tooltip("EV at ISO 100: manual, and where auto starts after a cut or a load"))
            .field<&view_exposure_t::compensation>(step(0.1), units::EV, tooltip("On top of either mode"))
            .field<&view_exposure_t::min_ev100>(label("Min EV100"), step(0.1), units::EV,
                                                tooltip("The metered EV100 is clamped into this range"),
                                                visible_if<&is_auto>)
            .field<&view_exposure_t::max_ev100>(label("Max EV100"), step(0.1), units::EV, visible_if<&is_auto>)
            .field<&view_exposure_t::meter_low>(
                range(0.0, 100.0), units::PERCENT,
                tooltip("The mean of this band of the luminance histogram, in percent of the pixels"),
                visible_if<&is_auto>)
            .field<&view_exposure_t::meter_high>(range(0.0, 100.0), units::PERCENT, visible_if<&is_auto>)
            .field<&view_exposure_t::adapt_to_bright>(min(0.0), units::PER_SECOND, tooltip("Towards a brighter scene"),
                                                      visible_if<&is_auto>)
            .field<&view_exposure_t::adapt_to_dark>(min(0.0), units::PER_SECOND, tooltip("Towards a darker scene"),
                                                    visible_if<&is_auto>);

        structure<view_bloom_t>(types, label("Bloom"),
                                tooltip("Light spreading around what is bright, as in a lens or an eye"))
            .field<&view_bloom_t::strength>(
                range(0.0, 1.0),
                tooltip("The share of each pixel's light that spreads. A few percent look like a lens, "
                        "0: off"))
            .field<&view_bloom_t::radius>(
                range(0.0, 1.0), tooltip("How far: 0 close around the light, 0.5 as in an eye, 1 a haze over the view"),
                visible_if<&has_bloom>);

        structure<view_grade_t>(types, label("Grade"),
                                tooltip("Around the tonemap: on the scene's light first, then on the encoded signal"))
            .field<&view_grade_t::white_balance>(range(1000.0, 40000.0), logarithmic, units::KELVIN,
                                                 tooltip("The colour temperature that renders white"))
            .field<&view_grade_t::tint>(tooltip("Green (-) to magenta (+) on top of the white balance"))
            .field<&view_grade_t::contrast>(min(0.0), tooltip("A power around middle grey (0.18)"))
            .field<&view_grade_t::saturation>(min(0.0))
            .field<&view_grade_t::lift>(tooltip("Encoded: gain x (x + lift x (1 - x)), then ^ (1 / gamma)"))
            .field<&view_grade_t::gamma>(min(0.01))
            .field<&view_grade_t::gain>(min(0.0));

        structure<view_lut_t>(
            types, label("LUT"),
            tooltip("A .cube grade on the encoded signal after lift / gamma / gain; volumes crossfade two"))
            .field<&view_lut_t::asset>(label("LUT"))
            .field<&view_lut_t::contribution>(range(0.0, 1.0), visible_if<&has_lut>);

        structure<view_vignette_t>(types, label("Vignette"))
            .field<&view_vignette_t::strength>(min(0.0), tooltip("0: off"))
            .field<&view_vignette_t::radius>(min(0.0), visible_if<&has_vignette>);

        data_type<view_profile_t>(types, label("View Profile"), icon("view_profile"), partial)
            .field<&view_profile_t::exposure>()
            .field<&view_profile_t::bloom>()
            .field<&view_profile_t::tonemap>()
            .field<&view_profile_t::grade>()
            .field<&view_profile_t::lut>()
            .field<&view_profile_t::vignette>()
            .field<&view_profile_t::grain>(min(0.0), tooltip("0: off"));
    }
} // namespace tau::reflection
