#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"

// a view's image values: on the camera, in profile assets that volumes blend in (a profile asset sets any leaves)
namespace tau
{
    struct lut_t;

    enum class exposure_mode_e : u8
    {
        MANUAL,
        AUTO,
    };

    enum class tonemap_e : u8
    {
        OFF,
        ACES,
        REINHARD,
        AGX,
        PBR_NEUTRAL,
    };

    // exposure.h
    struct TAU_ENGINE_API view_exposure_t
    {
        exposure_mode_e mode = exposure_mode_e::AUTO;
        f32 ev100 = 12.0f;
        // EV
        f32 compensation = 0.0f;
        f32 min_ev100 = -6.0f;
        f32 max_ev100 = 18.0f;
        // percent
        f32 meter_low = 10.0f;
        f32 meter_high = 90.0f;
        // 1/s
        f32 adapt_to_bright = 3.0f;
        f32 adapt_to_dark = 1.0f;

        bool operator==(const view_exposure_t&) const = default;
    };

    // final_pass.slang
    struct TAU_ENGINE_API view_grade_t
    {
        // kelvin
        f32 white_balance = 6500.0f;
        f32 tint = 0.0f;
        f32 contrast = 1.0f;
        f32 saturation = 1.0f;
        vec3 lift = {};
        vec3 gamma = {1.0f, 1.0f, 1.0f};
        vec3 gain = {1.0f, 1.0f, 1.0f};

        bool operator==(const view_grade_t&) const = default;
    };

    struct TAU_ENGINE_API view_lut_t
    {
        asset_t<lut_t> asset;
        f32 contribution = 1.0f;

        bool operator==(const view_lut_t&) const = default;
    };

    // post/bloom.h
    struct TAU_ENGINE_API view_bloom_t
    {
        // the share of each pixel's light that spreads around it, 0: off
        f32 strength = 0.0f;
        // how far: 0 close around the light, 1 across the view
        f32 radius = 0.5f;

        bool operator==(const view_bloom_t&) const = default;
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
        view_bloom_t bloom;
        tonemap_e tonemap = tonemap_e::ACES;
        view_grade_t grade;
        view_lut_t lut;
        view_vignette_t vignette;
        // 0: off
        f32 grain = 0.0f;

        bool operator==(const view_profile_t&) const = default;
    };
} // namespace tau
