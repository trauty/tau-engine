// the image a view shows (final_pass.h): the pre-exposed HDR graded, tonemapped and sRGB-encoded into a 10-bit display
// image (SMAA and the display effects read it), then the output pass quantises it into the sRGB final output with the
// grain and a triangular dither
import tau_color;
import tau_globals;
import tau_noise;
import tau_sampling;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(FinalPassParams, params);
TAU_PARAMS(OutputPassParams, output_params);

static const float MIDDLE_GREY = 0.18f;

float3 tonemap(float3 c, uint op)
{
    switch (op)
    {
    case TAU_TONEMAP_ACES: return tonemap_aces(c);
    case TAU_TONEMAP_REINHARD: return tonemap_reinhard(c);
    case TAU_TONEMAP_AGX: return tonemap_agx(c);
    case TAU_TONEMAP_PBR_NEUTRAL: return tonemap_pbr_neutral(c);
    default: return saturate(c);
    }
}

// the 10-bit code chosen here: the store's own conversion rounds a little low (up to ~0.06 of a step measured), the
// code's centre survives it
float3 to_10_bit(float3 e) { return floor(saturate(e) * 1023.0f + 0.5f) / 1023.0f; }

// scene-referred: vignette, white balance, contrast, saturation; then the tonemap and the encode; display-referred:
// lift / gamma / gain and the LUTs on the encoded signal
// LUT, BLOOM: kernels of their own (a branch the plain kernel keeps out: the LUTs' code shape cost 0.015 ms untaken)
void final_pass<let LUT : bool, let BLOOM : bool>(uint3 tid)
{
    const FinalPassParams p = params;
    RWTexture2D<float4> display = getStorageImage(p.display);
    uint2 size;
    display.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    float3 c = getTexture(p.hdr).Load(int3(tid.xy, 0)).rgb;
    if ((p.flags & TAU_FINAL_RAW) != 0u)
    {
        display[tid.xy] = float4(to_10_bit(linear_to_srgb(c)), 1.0f);
        return;
    }

    c = max(c, 0.0f);
    if (BLOOM)
    {
        const float2 uv = min((float2(tid.xy) + 0.5f) * p.bloom_scale, p.bloom_max);
        const float3 bloom = getTexture(p.bloom).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f).rgb;
        c = lerp(c, bloom, p.bloom_strength);
    }
    if ((p.flags & TAU_FINAL_VIGNETTE) != 0u)
    {
        const float2 centred = (float2(tid.xy) + 0.5f) / float2(size) - 0.5f;
        const float d = length(centred) / max(p.vignette_radius, 1e-4f);
        c *= 1.0f - saturate(d * d) * p.vignette;
    }
    if ((p.flags & TAU_FINAL_WHITE_BALANCE) != 0u) { c = max(mul(p.white_balance, float4(c, 0.0f)), 0.0f); }
    if ((p.flags & TAU_FINAL_CONTRAST) != 0u) { c = MIDDLE_GREY * pow(c / MIDDLE_GREY, p.contrast); }
    if ((p.flags & TAU_FINAL_SATURATION) != 0u) { c = max(lerp(float3(luminance(c)), c, p.saturation), 0.0f); }

    float3 e = linear_to_srgb(tonemap(c, p.tonemap));
    if ((p.flags & TAU_FINAL_LGG) != 0u)
    {
        e = p.gain.xyz * (e + p.lift.xyz * (1.0f - e));
        e = saturate(pow(max(e, 0.0f), p.inv_gamma.xyz));
    }
    // each LUT's texel centres span [0, 1]: its first and last centres at 0 and 1
    if (LUT)
    {
        float3 graded = e;
        [ForceUnroll]
        for (uint i = 0u; i < 2u; i++)
        {
            if (p.lut_amount[i] <= 0.0f) { continue; }
            const float n = p.lut_size[i];
            const float3 uvw = e * ((n - 1.0f) / n) + 0.5f / n;
            const float3 looked = getTexture3D(p.lut[i]).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uvw, 0.0f).rgb;
            graded += p.lut_amount[i] * (looked - e);
        }
        e = saturate(graded);
    }
    display[tid.xy] = float4(to_10_bit(e), 1.0f);
}

// switch LUT: colour grading through the LUTs; BLOOM: the bloom's share mixed in
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_final_pass<let LUT : bool, let BLOOM : bool>(uint3 tid: SV_DispatchThreadID) { final_pass<LUT, BLOOM>(tid); }

struct OutputVertex
{
    float4 position : SV_Position;
};

[shader("vertex")]
OutputVertex vs_output(uint vertex_id: SV_VertexID)
{
    OutputVertex o;
    o.position = fullscreen_position(vertex_id);
    return o;
}

[RenderTargetsConfig]
struct OutputOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

// the target encodes what this writes: the encoded value goes out decoded
[shader("fragment")]
[Raster("vs_output", "Opaque", 0, 0, "None")]
OutputOut fs_output(OutputVertex v)
{
    const OutputPassParams p = output_params;
    Texture2D display = getTexture(p.display);
    uint2 size;
    display.GetDimensions(size.x, size.y);
    const uint2 px = min(uint2(v.position.xy), size - 1u);
    float3 c = display.Load(int3(px, 0)).rgb;

    if ((p.flags & TAU_OUTPUT_GRAIN) != 0u)
    {
        uint g = rng_seed(px, noise_index(NOISE_GRAIN));
        c += (rng_next(g) - 0.5f) * p.grain;
    }
    // triangular, +-1 LSB, faded out at black so it does not lift it; blue noise: its error lies in fine detail alone,
    // in every frame and over a few
    if ((p.flags & TAU_OUTPUT_DITHER) != 0u)
    {
        const float u = screen_noise(px, NOISE_DITHER).x;
        const float tr = u < 0.5f ? sqrt(2.0f * u) - 1.0f : 1.0f - sqrt(2.0f - 2.0f * u);
        c += tr * (1.0f / 255.0f) * saturate(c * 255.0f);
    }

    // the byte chosen here: the target's sRGB encode rounds loosely (1-LSB flips in 15 % of pixels measured), the
    // byte's centre survives it
    OutputOut o;
    o.color = float4(srgb_to_linear(floor(saturate(c) * 255.0f + 0.5f) / 255.0f), 1.0f);
    return o;
}
