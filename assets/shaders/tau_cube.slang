// cube texels and their GGX prefilter: the sky's derived cube (sky.slang) and the reflection probes (refl_probe.slang)
module tau_cube;

import tau_globals;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// a cube texel's direction, uv in [-1, 1] over the face; Vulkan's face order and orientation; not normalised
public float3 face_dir(uint face, float2 uv)
{
    switch (face)
    {
    case 0: return float3(1.0f, -uv.y, -uv.x);
    case 1: return float3(-1.0f, -uv.y, uv.x);
    case 2: return float3(uv.x, 1.0f, uv.y);
    case 3: return float3(uv.x, -1.0f, -uv.y);
    case 4: return float3(uv.x, -uv.y, 1.0f);
    default: return float3(-uv.x, -uv.y, -1.0f);
    }
}

public float2 texel_uv(uint2 t, uint size) { return (float2(t) + 0.5f) / float(size) * 2.0f - 1.0f; }

public float2 hammersley(uint i, uint n)
{ return float2((float(i) + 0.5f) / float(n), float(reversebits(i)) * 2.3283064365386963e-10f); }

// an orthonormal basis around n (Duff et al. 2017)
public void make_basis(float3 n, out float3 t, out float3 b)
{
    const float s = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float c = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// GGX (n = v = r, split sum) around n at this roughness with filtered importance sampling (Krivanek & Colbert 2008):
// each sample reads the source's level matching its solid angle over a level-0 texel's (omega_p, at a face centre),
// + lod_bias, at most max_lod
public float3 ggx_prefilter(TextureCube src, float3 n, float rough, uint samples, float omega_p, float lod_bias,
                            float max_lod)
{
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float a = rough * rough;
    const float a2 = a * a;
    float3 tb, bb;
    make_basis(n, tb, bb);
    float3 sum = 0.0f;
    float wsum = 0.0f;
    for (uint i = 0; i < samples; i++)
    {
        const float2 u = hammersley(i, samples);
        const float phi = 2.0f * PI * u.x;
        // GGX D importance sampling of h
        const float ct = sqrt((1.0f - u.y) / (1.0f + (a2 - 1.0f) * u.y));
        const float st = sqrt(max(1.0f - ct * ct, 0.0f));
        const float3 h = tb * (st * cos(phi)) + bb * (st * sin(phi)) + n * ct;
        const float3 l = 2.0f * dot(n, h) * h - n;
        const float nl = dot(n, l);
        if (nl <= 0.0f) { continue; }
        const float dd = ct * ct * (a2 - 1.0f) + 1.0f;
        // D(h) (n.h) / (4 v.h) with v = n
        const float pdf = a2 / (PI * dd * dd) * 0.25f;
        const float omega_s = 1.0f / (float(samples) * pdf + 1e-6f);
        const float lod = clamp(0.5f * log2(omega_s / omega_p) + lod_bias, 0.0f, max_lod);
        sum += src.SampleLevel(smp, l, lod).rgb * nl;
        wsum += nl;
    }
    return wsum > 0.0f ? sum / wsum : 0.0f;
}
