// shared-exponent RGB9E5 packing (VK_FORMAT_E5B9G9R9_UFLOAT_PACK32's bit layout): up to 65408, 9 bits of mantissa
module tau_rgb9e5;

// mantissas floor(c / step + u): u 0.5 rounds to nearest
uint pack_rgb9e5_offset(float3 c, float3 u)
{
    // (511 / 512) x 2^16
    static const float MAX_RGB9E5 = 65408.0f;
    c = clamp(c, 0.0f, MAX_RGB9E5);
    const float maxc = max(c.r, max(c.g, c.b));
    // biased (15) + 1
    int e = max(-16, int(floor(log2(max(maxc, 1e-30f))))) + 16;
    float denom = exp2(float(e - 15 - 9));
    uint3 m = uint3(floor(c / denom + u));
    if (max(m.r, max(m.g, m.b)) >= 512u)
    {
        denom *= 2.0f;
        e += 1;
        m = uint3(floor(c / denom + u));
    }
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

public uint pack_rgb9e5(float3 c) { return pack_rgb9e5_offset(c, 0.5f); }

// stochastic rounding for a history blended in small steps: unbiased, where rounding to nearest stalls up to half a
// step / blend short of the target (the step shared by all three channels). random: a fresh word per texel and write
public uint pack_rgb9e5_stochastic(float3 c, uint random)
{
    const float3 u = (float3(uint3(random, random >> 10, random >> 20) & 1023u) + 0.5f) * (1.0f / 1024.0f);
    return pack_rgb9e5_offset(c, u);
}

public float3 unpack_rgb9e5(uint v)
{
    const float scale = exp2(float(int(v >> 27) - 15 - 9));
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}
