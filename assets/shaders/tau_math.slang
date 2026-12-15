// constants and small helpers shared by every module and material class (exported through tau_globals)
module tau_math;

public static const float PI = 3.14159265358979f;

// a float's half bits in the low 16 and back, without 16-bit types (f32tof16 needs Float16 + Int16)
public uint half_bits(float x) { return packHalf2x16(float2(x, 0.0f)); }
public float half_value(uint bits) { return unpackHalf2x16ToFloat(bits).x; }

// Rec. 709 / linear sRGB weights
public float luminance(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// orthonormal basis around n (Duff et al. 2017)
public void make_basis(float3 n, out float3 t, out float3 b)
{
    const float s = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float c = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// PCG white noise
public uint pcg_hash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// lowbias32
public uint hash_lowbias(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

public uint hash_u32(uint id)
{
    uint h = id * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return h;
}

// a distinct, never dark colour per id (debug views)
public float3 hash_color(uint id)
{
    const uint h = hash_u32(id);
    return float3(h & 0xFFu, (h >> 8) & 0xFFu, (h >> 16) & 0xFFu) / 255.0f * 0.8f + 0.2f;
}
