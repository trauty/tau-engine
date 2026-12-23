#pragma once

#include "tau/defines.h"
#include "tau/math.h"

#include <vector>

// values along something (a life, a distance, time) by a few keys: fields of components and data assets, inputs of
// nodes. Shaders read the same keys (tau_curve.slang)
namespace tau
{
    enum class curve_key_e : u8
    {
        // round, never past its neighbours' values, flat at the curve's ends
        SMOOTH,
        // straight to its neighbours
        LINEAR,
        // the same until the next key
        STEP,
        // by its own slopes
        FREE,
    };

    struct curve_key_t
    {
        f32 at = 0.0f;
        f32 value = 0.0f;
        curve_key_e shape = curve_key_e::SMOOTH;
        // FREE: value per at, towards the key and away from it
        f32 slope_in = 0.0f;
        f32 slope_out = 0.0f;
    };

    struct TAU_ENGINE_API curve_t
    {
        // ascending
        std::vector<curve_key_t> keys;

        // held before the first key and after the last one; 1 without keys
        f32 at(f32 x) const;
    };

    struct gradient_key_t
    {
        f32 at = 0.0f;
        // linear, a: opacity
        vec4 color = {1.0f, 1.0f, 1.0f, 1.0f};
    };

    struct TAU_ENGINE_API gradient_t
    {
        // ascending
        std::vector<gradient_key_t> keys;

        // straight from key to key, held outside them; white without keys
        vec4 at(f32 x) const;
    };

    namespace curves
    {
        // by `at`, equal ones as they were
        TAU_ENGINE_API void sort(curve_t& curve);
        TAU_ENGINE_API void sort(gradient_t& gradient);

        // as shaders read them (tau_curve.slang's CurveKey), TAU_CURVE_KEY_FLOATS a key
        TAU_ENGINE_API void write_keys(const curve_t& curve, f32* out);
        TAU_ENGINE_API void write_keys(const gradient_t& gradient, f32* out);
    } // namespace curves
} // namespace tau
