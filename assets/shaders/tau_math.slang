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

// PCG3D (Jarzynski and Olano 2020): three hashes of three words
public uint3 pcg3d(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// x rounded to one of the two half floats around it, up with the probability of its place between them (u in [0, 1)):
// unbiased, and exactly a half, so a store keeps it whatever the device's own rounding (implementation-defined, some
// GPUs truncate). A history blended in small steps stalls short of its target in half floats otherwise (up to ~n ulp
// at a 1 / n blend)
public float round_half_stochastic(float x, float u)
{
    const uint bits = asuint(x);
    // the half's ulp as an f32 exponent: 2^(e - 10) for a normal half, 2^-24 below
    const uint e = max((bits >> 23u) & 0xFFu, 113u) - 10u;
    const float t = abs(x) * asfloat((254u - e) << 23u);
    const float f = floor(t);
    const float r = min((u < t - f ? f + 1.0f : f) * asfloat(e << 23u), 65504.0f);
    return asfloat(asuint(r) | (bits & 0x80000000u));
}

public vector<float, N> round_half_stochastic<let N : int>(vector<float, N> x, vector<float, N> u)
{
    vector<float, N> r;
    [ForceUnroll]
    for (int k = 0; k < N; ++k) { r[k] = round_half_stochastic(x[k], u[k]); }
    return r;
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

// a normal map's sample in tangent space. Three channels come as they are: the filtered vector, shorter the more its
// texels disagree. Compressed ones hold x and y (BC5, blue reads 0): z rebuilt, unit length
public float3 decode_normal_map(float4 texel)
{
    const float3 n = texel.xyz * 2.0f - 1.0f;
    return texel.z > 0.0f ? n : float3(n.xy, sqrt(saturate(1.0f - dot(n.xy, n.xy))));
}

// a distinct, never dark colour per id (debug views)
public float3 hash_color(uint id)
{
    const uint h = hash_u32(id);
    return float3(h & 0xFFu, (h >> 8) & 0xFFu, (h >> 16) & 0xFFu) / 255.0f * 0.8f + 0.2f;
}
