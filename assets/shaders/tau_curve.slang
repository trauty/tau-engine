// curves and gradients read by their keys (tau/curve.h), nothing baked: inputs of nodes, "at" what lies there
module tau_curve;

import tau_globals;

#include "tau/rhi/shader_shared.h"

struct CurveKey
{
    float at;
    // a curve from here to the next key: x + d * (y + d * (z + d * w)), d from the key; a gradient's colour
    float4 value;
};

CurveKey curve_key(uint64_t keys, uint i) { return getBufferAs<CurveKey>(keys).load_at(i * 4u * TAU_CURVE_KEY_FLOATS); }

// the last key at or before x, 0 before the first
uint curve_key_at(uint64_t keys, uint count, float x)
{
    uint i = 0u;
    while (i + 1u < count && getBufferAs<float>(keys).load_at((i + 1u) * 4u * TAU_CURVE_KEY_FLOATS) <= x) { ++i; }
    return i;
}

public struct Curve
{
    uint64_t keys;
    uint count;

    // the keys' address, how many
    public __init(uint3 ref)
    {
        keys = uint64_t(ref.x) | (uint64_t(ref.y) << 32);
        count = ref.z;
    }

    // held before the first key and after the last one; 1 without keys
    public float at(float x)
    {
        if (count == 0u) { return 1.0f; }
        const CurveKey k = curve_key(keys, curve_key_at(keys, count, x));
        const float d = max(x - k.at, 0.0f);
        return k.value.x + d * (k.value.y + d * (k.value.z + d * k.value.w));
    }
};

public struct Gradient
{
    uint64_t keys;
    uint count;

    public __init(uint3 ref)
    {
        keys = uint64_t(ref.x) | (uint64_t(ref.y) << 32);
        count = ref.z;
    }

    // straight from key to key, held outside them; white without keys
    public float4 at(float x)
    {
        if (count == 0u) { return 1.0f; }
        const uint i = curve_key_at(keys, count, x);
        const CurveKey a = curve_key(keys, i);
        const CurveKey b = curve_key(keys, min(i + 1u, count - 1u));
        const float h = b.at - a.at;
        return lerp(a.value, b.value, h > 0.0f ? saturate((x - a.at) / h) : 0.0f);
    }
};
