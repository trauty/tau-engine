#include "tau/curve.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace tau
{
    namespace
    {
        // the last key at or before x, 0 before the first
        template <typename K>
        size_t key_at(const std::vector<K>& keys, f32 x)
        {
            size_t i = 0;
            while (i + 1 < keys.size() && keys[i + 1].at <= x) { i++; }
            return i;
        }

        f32 slope_between(const curve_key_t& a, const curve_key_t& b)
        { return b.at > a.at ? (b.value - a.value) / (b.at - a.at) : 0.0f; }

        // the harmonic mean of both sides' slopes, by their widths: what lies between two keys stays between them
        f32 smooth_slope(const std::vector<curve_key_t>& keys, size_t i)
        {
            if (i == 0 || i + 1 == keys.size()) { return 0.0f; }
            const f32 before = slope_between(keys[i - 1], keys[i]);
            const f32 after = slope_between(keys[i], keys[i + 1]);
            if (before * after <= 0.0f || keys[i - 1].shape == curve_key_e::STEP) { return 0.0f; }
            const f32 h0 = keys[i].at - keys[i - 1].at;
            const f32 h1 = keys[i + 1].at - keys[i].at;
            const f32 w0 = 2.0f * h1 + h0;
            const f32 w1 = h1 + 2.0f * h0;
            return (w0 + w1) / (w0 / before + w1 / after);
        }

        f32 slope_at(const std::vector<curve_key_t>& keys, size_t i, f32 straight, bool out)
        {
            switch (keys[i].shape)
            {
            case curve_key_e::SMOOTH: return smooth_slope(keys, i);
            case curve_key_e::FREE: return out ? keys[i].slope_out : keys[i].slope_in;
            default: return straight;
            }
        }

        // from a key to the next one: x + d * (y + d * (z + d * w)), d from the key
        vec4 segment(const std::vector<curve_key_t>& keys, size_t i)
        {
            const curve_key_t& a = keys[i];
            if (i + 1 >= keys.size() || a.shape == curve_key_e::STEP) { return {a.value, 0.0f, 0.0f, 0.0f}; }
            const f32 h = keys[i + 1].at - a.at;
            if (h <= 0.0f) { return {a.value, 0.0f, 0.0f, 0.0f}; }
            const f32 straight = slope_between(a, keys[i + 1]);
            const f32 from = slope_at(keys, i, straight, true);
            // a step's own arrival is straight
            const f32 to = slope_at(keys, i + 1, straight, false);
            return {a.value, from, (3.0f * straight - 2.0f * from - to) / h, (from + to - 2.0f * straight) / (h * h)};
        }
    } // namespace

    f32 curve_t::at(f32 x) const
    {
        if (keys.empty()) { return 1.0f; }
        const size_t i = key_at(keys, x);
        const vec4 s = segment(keys, i);
        const f32 d = std::max(x - keys[i].at, 0.0f);
        return s.x + d * (s.y + d * (s.z + d * s.w));
    }

    vec4 gradient_t::at(f32 x) const
    {
        if (keys.empty()) { return {1.0f, 1.0f, 1.0f, 1.0f}; }
        const size_t i = key_at(keys, x);
        const gradient_key_t& a = keys[i];
        const gradient_key_t& b = keys[std::min(i + 1, keys.size() - 1)];
        const f32 h = b.at - a.at;
        const f32 t = h > 0.0f ? std::clamp((x - a.at) / h, 0.0f, 1.0f) : 0.0f;
        return a.color + (b.color - a.color) * t;
    }

    namespace curves
    {
        void sort(curve_t& curve) { std::ranges::stable_sort(curve.keys, {}, &curve_key_t::at); }
        void sort(gradient_t& gradient) { std::ranges::stable_sort(gradient.keys, {}, &gradient_key_t::at); }

        void write_keys(const curve_t& curve, f32* out)
        {
            for (size_t i = 0; i < curve.keys.size(); i++, out += TAU_CURVE_KEY_FLOATS)
            {
                const vec4 s = segment(curve.keys, i);
                out[0] = curve.keys[i].at;
                std::memcpy(out + 1, &s, sizeof(s));
            }
        }

        void write_keys(const gradient_t& gradient, f32* out)
        {
            for (const gradient_key_t& k : gradient.keys)
            {
                out[0] = k.at;
                std::memcpy(out + 1, &k.color, sizeof(k.color));
                out += TAU_CURVE_KEY_FLOATS;
            }
        }
        static_assert(TAU_CURVE_KEY_FLOATS == 5);
    } // namespace curves
} // namespace tau

namespace tau::reflection
{
    namespace
    {
        bool is_free(const curve_key_t& k) { return k.shape == curve_key_e::FREE; }
    } // namespace

    void reflect_curves(types_t& types)
    {
        enumeration<curve_key_e>(types)
            .value<curve_key_e::SMOOTH>(tooltip("Round, never past its neighbours' values"))
            .value<curve_key_e::LINEAR>(tooltip("Straight to its neighbours"))
            .value<curve_key_e::STEP>(tooltip("The same until the next key"))
            .value<curve_key_e::FREE>(tooltip("By its own slopes"));
        structure<curve_key_t>(types, label("Key"))
            .field<&curve_key_t::at>()
            .field<&curve_key_t::value>()
            .field<&curve_key_t::shape>()
            .field<&curve_key_t::slope_in>(visible_if<&is_free>)
            .field<&curve_key_t::slope_out>(visible_if<&is_free>);
        structure<curve_t>(types, label("Curve")).field<&curve_t::keys>();
        structure<gradient_key_t>(types, label("Key"))
            .field<&gradient_key_t::at>()
            .field<&gradient_key_t::color>(color);
        structure<gradient_t>(types, label("Gradient")).field<&gradient_t::keys>();
    }
} // namespace tau::reflection
