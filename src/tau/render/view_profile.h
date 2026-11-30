#pragma once

#include "tau/defines.h"

// a view's image values: on the camera, in profile assets that volumes blend in
// fields arrive with the parts that read them (grading and LUT: part 11)
namespace tau
{
    enum class exposure_mode_e : u8_t
    {
        MANUAL,
        AUTO,
    };

    enum class tonemap_e : u8_t
    {
        OFF,
        ACES,
        REINHARD,
    };

    struct TAU_ENGINE_API view_profile_t
    {
        exposure_mode_e exposure_mode = exposure_mode_e::AUTO;
        // EV at ISO 100: manual, and where auto starts after a cut or a load
        f32 ev100 = 12.0f;
        // in EV, on top of either mode
        f32 compensation = 0.0f;
        // auto: the metered EV100 is clamped into this range
        f32 auto_min_ev100 = -6.0f;
        f32 auto_max_ev100 = 18.0f;
        // auto: the mean of this band of the luminance histogram, in percent of the pixels
        f32 meter_low = 10.0f;
        f32 meter_high = 90.0f;
        // auto: 1/s towards a brighter / a darker scene
        f32 adapt_to_bright = 3.0f;
        f32 adapt_to_dark = 1.0f;
        tonemap_e tonemap = tonemap_e::ACES;
        f32 contrast = 1.0f;
        f32 saturation = 1.0f;
        // 0: off
        f32 vignette = 0.0f;
        f32 vignette_radius = 0.75f;
        // 0: off
        f32 grain = 0.0f;

        bool operator==(const view_profile_t&) const = default;
    };
} // namespace tau
