#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"

// a view's image values: on the camera, in profile assets that volumes blend in (a profile asset sets any leaves)
namespace tau
{
    struct lut_t;

    enum class exposure_mode_e : u8_t
    {
        MANUAL,
        AUTO,
    };

    enum class tonemap_e : u8_t
    {
        OFF,
        // the Narkowicz fit, per channel
        ACES,
        REINHARD,
        // Blender's, hue-preserving towards white
        AGX,
        // Khronos PBR Neutral: base colours kept up to the highlights
        PBR_NEUTRAL,
    };

    // the renderer's pre-exposure (exposure.h)
    struct TAU_ENGINE_API view_exposure_t
    {
        exposure_mode_e mode = exposure_mode_e::AUTO;
        // EV at ISO 100: manual, and where auto starts after a cut or a load
        f32 ev100 = 12.0f;
        // in EV, on top of either mode
        f32 compensation = 0.0f;
        // auto: the metered EV100 is clamped into this range
        f32 min_ev100 = -6.0f;
        f32 max_ev100 = 18.0f;
        // auto: the mean of this band of the luminance histogram, in percent of the pixels
        f32 meter_low = 10.0f;
        f32 meter_high = 90.0f;
        // auto: 1/s towards a brighter / a darker scene
        f32 adapt_to_bright = 3.0f;
        f32 adapt_to_dark = 1.0f;

        bool operator==(const view_exposure_t&) const = default;
    };

    // around the tonemap (final_pass.slang): on the scene's light first, then on the encoded signal
    struct TAU_ENGINE_API view_grade_t
    {
        // the colour temperature that renders white (K), green (-) to magenta (+) on top
        f32 white_balance = 6500.0f;
        f32 tint = 0.0f;
        // a power around middle grey (0.18)
        f32 contrast = 1.0f;
        f32 saturation = 1.0f;
        // encoded: gain x (x + lift x (1 - x)), then ^ (1 / gamma)
        vec3 lift = {};
        vec3 gamma = {1.0f, 1.0f, 1.0f};
        vec3 gain = {1.0f, 1.0f, 1.0f};

        bool operator==(const view_grade_t&) const = default;
    };

    // a .cube grade on the encoded signal after lift / gamma / gain; volumes crossfade two
    struct TAU_ENGINE_API view_lut_t
    {
        asset_t<lut_t> asset;
        f32 contribution = 1.0f;

        bool operator==(const view_lut_t&) const = default;
    };

    struct TAU_ENGINE_API view_vignette_t
    {
        // 0: off
        f32 strength = 0.0f;
        f32 radius = 0.75f;

        bool operator==(const view_vignette_t&) const = default;
    };

    struct TAU_ENGINE_API view_profile_t
    {
        view_exposure_t exposure;
        tonemap_e tonemap = tonemap_e::ACES;
        view_grade_t grade;
        view_lut_t lut;
        view_vignette_t vignette;
        // 0: off
        f32 grain = 0.0f;

        bool operator==(const view_profile_t&) const = default;
    };
} // namespace tau
