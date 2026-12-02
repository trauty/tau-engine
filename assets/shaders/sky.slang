// an HDRI's derived data, once per change (sky.cpp); the cube is normalised, sky_radiance scales it at lookup
//   cs_sky_prefilter: GGX (n = v = r, split sum) with filtered importance sampling (Krivanek & Colbert 2008) of the
//     box-filtered cube into TAU_SKY_SPECULAR_SIZE faces; level m holds roughness m / (mips - 1), level 0 the cube
//   cs_sky_sh: the cosine-convolved L2 SH / pi of one of its levels (at most TAU_SKY_SH_SIZE a side)
// and cs_sky_background: a view with nothing drawn, only the sky (any sky)
import tau_cube;
import tau_globals;
import tau_sky;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_sky_prefilter(uint3 tid: SV_DispatchThreadID)
{
    const SkyParams p = getBufferAs<SkyParams>(pc.object_buffer)[0];
    const uint size = TAU_SKY_SPECULAR_SIZE >> p.mip;
    if (any(tid.xy >= size)) { return; }
    const uint face = tid.z;
    const float3 n = normalize(face_dir(face, texel_uv(tid.xy, size)));
    TextureCube src = getTextureCube(p.source);
    float3 c;
    if (p.mip == 0u)
    {
        // the source's level with this one's texels
        c = src.SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), n, max(log2(float(p.source_size) / float(size)), 0.0f))
                .rgb;
    }
    else
    {
        // a source level-0 texel's solid angle (at a face centre), for the sample's level
        const float omega_p = 4.0f * PI / (6.0f * float(p.source_size * p.source_size));
        c = ggx_prefilter(src, n, float(p.mip) / float(TAU_SKY_SPECULAR_MIPS - 1u), p.samples, omega_p, p.lod_bias,
                          float(p.source_mips - 1u));
    }
    getStorageImageArray(p.target) [uint3(tid.xy, face)] = float4(c, 1.0f);
}

static const uint SH_THREADS = 64;
groupshared float3 gs_sh[9][SH_THREADS];
groupshared float gs_w[SH_THREADS];

[shader("compute")]
[numthreads(SH_THREADS, 1, 1)]
void cs_sky_sh(uint3 ltid: SV_GroupThreadID)
{
    const SkyParams p = getBufferAs<SkyParams>(pc.object_buffer)[0];
    const uint level = p.source_size > TAU_SKY_SH_SIZE ? firstbithigh(p.source_size / TAU_SKY_SH_SIZE) : 0u;
    const uint size = max(p.source_size >> level, 1u);
    TextureCube src = getTextureCube(p.source);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    float3 acc[9] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float wsum = 0.0f;
    for (uint i = ltid.x; i < size * size * 6u; i += SH_THREADS)
    {
        const uint face = i / (size * size);
        const uint2 t = uint2(i % size, (i / size) % size);
        const float2 uv = texel_uv(t, size);
        const float3 d = normalize(face_dir(face, uv));
        const float d2 = 1.0f + dot(uv, uv);
        // the texel's solid angle
        const float w = 4.0f / float(size * size) / (d2 * sqrt(d2));
        // a texel centre: bilinear reads the texel
        const float3 l = src.SampleLevel(smp, d, float(level)).rgb * w;
        acc[0] += l * 0.282095f;
        acc[1] += l * (0.488603f * d.y);
        acc[2] += l * (0.488603f * d.z);
        acc[3] += l * (0.488603f * d.x);
        acc[4] += l * (1.092548f * d.x * d.y);
        acc[5] += l * (1.092548f * d.y * d.z);
        acc[6] += l * (0.315392f * (3.0f * d.z * d.z - 1.0f));
        acc[7] += l * (1.092548f * d.x * d.z);
        acc[8] += l * (0.546274f * (d.x * d.x - d.y * d.y));
        wsum += w;
    }
    for (uint k = 0; k < 9; k++) { gs_sh[k][ltid.x] = acc[k]; }
    gs_w[ltid.x] = wsum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = SH_THREADS / 2; s > 0; s >>= 1)
    {
        if (ltid.x < s)
        {
            for (uint k = 0; k < 9; k++) { gs_sh[k][ltid.x] += gs_sh[k][ltid.x + s]; }
            gs_w[ltid.x] += gs_w[ltid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (ltid.x != 0) { return; }
    // the solid angles summed to 4 pi exactly; the clamped cosine's bands over pi: 1, 2/3, 1/4
    const float norm = 4.0f * PI / gs_w[0];
    // SkySH.c
    float4* out = (float4*)p.sh;
    for (uint k = 0; k < 9; k++)
    {
        const float band = k == 0 ? 1.0f : k < 4 ? 2.0f / 3.0f : 0.25f;
        out[k] = float4(gs_sh[k][0] * (norm * band), 0.0f);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_sky_background(uint3 tid: SV_DispatchThreadID)
{
    const SkyParams p = getBufferAs<SkyParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    getStorageImage(p.target) [tid.xy] = float4(sky_background(tid.xy) * globals.exposure, 1.0f);
}
