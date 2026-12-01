// shared-exponent RGB9E5 packing (VK_FORMAT_E5B9G9R9_UFLOAT_PACK32's bit layout): up to 65408, 9 bits of mantissa
module tau_rgb9e5;

public uint pack_rgb9e5(float3 c)
{
    // (511 / 512) x 2^16
    static const float MAX_RGB9E5 = 65408.0f;
    c = clamp(c, 0.0f, MAX_RGB9E5);
    const float maxc = max(c.r, max(c.g, c.b));
    // biased (15) + 1
    int e = max(-16, int(floor(log2(max(maxc, 1e-30f))))) + 16;
    float denom = exp2(float(e - 15 - 9));
    if (int(floor(maxc / denom + 0.5f)) == 512)
    {
        denom *= 2.0f;
        e += 1;
    }
    const uint3 m = uint3(floor(c / denom + 0.5f));
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

public float3 unpack_rgb9e5(uint v)
{
    const float scale = exp2(float(int(v >> 27) - 15 - 9));
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}
