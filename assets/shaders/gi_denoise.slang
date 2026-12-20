// the screen GI's denoise (gi_screen.h): a separable bilateral Gaussian over the gather's luma SH pair at gather
// resolution, one axis per dispatch. Each 64-wide group loads its line and an apron of the largest radius into
// groupshared (FP16), then filters; weights: Gaussian x geometric normal, floored, x the tap's distance from the
// centre's tangent plane over its depth (coplanar taps weigh the same at any distance and slant), x a world-space
// Gaussian of the tap's distance (WORLD_SIGMA m: a screen footprint grows with distance and would take in what the
// centre does not see, the ground outside an enclosure's mouth), narrowed to `settled` of it for a texel with history
// (the recursion compounds each frame's spread: a dark enclosure took in its lit mouth). Neighbours are not weighted by their own hit
// distance: that ties the weight to the sample's value and biases corners dark. REGIONS: taps of the texel's region
// only (regions.h; its id beside the normal)
import tau_gi_screen;
import tau_globals;
import tau_noise;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

static const uint TILE = TAU_GI_DENOISE_GROUP + 2u * TAU_GI_DENOISE_MAX_RADIUS;
// FP16 pairs (packHalf2x16: no 16-bit types)
groupshared uint2 gs_sh[TILE];
groupshared uint gs_l1[TILE];
// the texel's pick, camera-relative | its linear depth (0: none, or past the screen's edge)
groupshared float4 gs_pos[TILE];
// its geometric normal | REGIONS: its pick's region
groupshared uint2 gs_normal[TILE];

uint2 pack4(float4 v) { return uint2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }
float4 unpack4(uint2 v) { return float4(unpackHalf2x16ToFloat(v.x), unpackHalf2x16ToFloat(v.y)); }

int2 to_texel(uint axis, uint along, uint across) { return axis == 0u ? int2(along, across) : int2(across, along); }

[shader("compute")]
[numthreads(TAU_GI_DENOISE_GROUP, 1, 1)]
void cs_gi_denoise<let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID)
{
    const GiDenoiseParams p = getBufferAs<GiDenoiseParams>(pc.object_buffer)[0];
    const uint2 gsize = gather_size(p.scale);
    const uint length = p.axis == 0u ? gsize.x : gsize.y;
    const uint across = gid.y;
    const int base = int(gid.x * TAU_GI_DENOISE_GROUP) - int(TAU_GI_DENOISE_MAX_RADIUS);
    int radius = int(min(p.radius, TAU_GI_DENOISE_MAX_RADIUS));
    const int young_r = int(min(p.young_radius, TAU_GI_DENOISE_MAX_RADIUS));
    const uint2 pick = gather_pick(p.scale, globals.noise_frame);

    for (uint i = gtid.x; i < TILE; i += TAU_GI_DENOISE_GROUP)
    {
        const int a = clamp(base + int(i), 0, int(length) - 1);
        const int2 gp = to_texel(p.axis, uint(a), across);
        gs_sh[i] = pack4(getStorageImage(p.in_sh)[gp]);
        gs_l1[i] = packHalf2x16(getStorageImage(p.in_l1)[gp].xy);
        const uint guide = getStorageImageUint(p.guide)[gp];
        const float d = guide_depth(guide);
        // taps past the screen's edge are left out, not copies of the edge texel: a copy gave a just-revealed edge
        // texel up to half the kernel's weight, and a turn's leading edge is always at a border
        float4 pos = 0.0f;
        float region = 0.0f;
        if (base + int(i) >= 0 && base + int(i) < int(length) && d > 0.0f)
        {
            const uint2 px = min(uint2(gp) * p.scale + pick, globals.render_size - 1u);
            const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
            pos = float4(world_rel(uv, d), view_depth(d));
            if (REGIONS) { region = float(pixel_region(px)); }
        }
        gs_pos[i] = pos;
        gs_normal[i] = pack4(float4(guide_normal(guide), REGIONS ? region : 0.0f));
    }
    GroupMemoryBarrierWithGroupSync();

    const uint along = gid.x * TAU_GI_DENOISE_GROUP + gtid.x;
    if (along >= length || across >= (p.axis == 0u ? gsize.y : gsize.x)) { return; }
    const int2 out_p = to_texel(p.axis, along, across);
    const uint ci = gtid.x + TAU_GI_DENOISE_MAX_RADIUS;
    const float4 c0 = gs_pos[ci];
    if (c0.w <= 0.0f)
    {
        getStorageImage(p.out_sh)[out_p] = 0.0f;
        getStorageImage(p.out_l1)[out_p] = 0.0f;
        return;
    }
    const float4 nr0 = unpack4(gs_normal[ci]);
    const float3 n0 = nr0.xyz;
    float sigma = max(0.5f, float(radius) * TAU_GI_DENOISE_SIGMA);
    const float age = aux_age(getStorageImageUint(p.aux)[out_p]);
    // a texel with little history has few samples behind it: the full width for now
    if (young_r > 0)
    {
        const float young = saturate(1.0f - age / float(TAU_GI_YOUNG_FRAMES));
        radius = max(radius, int(lerp(float(radius), float(young_r), young) + 0.5f));
        sigma = lerp(sigma, float(radius) * 0.5f, young);
    }
    // the normal test tightens with history; without any every neighbour's normal counts (one ray says little), the
    // depth test still holds
    const float normal_exp = min(float(TAU_GI_DENOISE_NORMAL_CAP), age + 1.0f);
    const bool normal_test = age >= 1.0f;
    const float plane_k = TAU_GI_DENOISE_DEPTH_K / c0.w;

    // the world limit: a tap 3.5 sigma away weighs nothing, the loop ends there; log2(e) / (2 sigma^2)
    const float world_sigma =
        TAU_GI_DENOISE_WORLD_SIGMA * lerp(1.0f, p.settled, saturate(age / float(TAU_GI_YOUNG_FRAMES)));
    const float texel_m = c0.w * float(p.scale) * 2.0f / (abs(globals.projection[1][1]) * float(globals.render_size.y));
    radius = min(radius, int(min(ceil(3.5f * world_sigma / texel_m), float(TAU_GI_DENOISE_MAX_RADIUS))));
    const float world_k = 0.7213475f / (world_sigma * world_sigma);

    float4 sum_sh = 0.0f;
    float2 sum_l1 = 0.0f;
    float wsum = 0.0f;
    for (int k = -radius; k <= radius; ++k)
    {
        const uint j = uint(int(ci) + k);
        const float4 pj = gs_pos[j];
        if (pj.w <= 0.0f) { continue; }
        if (REGIONS && unpack4(gs_normal[j]).w != nr0.w) { continue; }
        // the plane and world weights in one exp2
        const float3 dw = pj.xyz - c0.xyz;
        const float wd = exp2(-abs(dot(n0, dw)) * plane_k - dot(dw, dw) * world_k);
        const float wn = normal_test ? pow(saturate(dot(n0, unpack4(gs_normal[j]).xyz)), normal_exp) : 1.0f;
        // the floor only for taps on the centre's plane
        const float wt = max(exp(-0.5f * float(k * k) / (sigma * sigma)) * wn, TAU_GI_DENOISE_FLOOR) * wd;
        const float4 s0 = unpack4(gs_sh[j]);
        const float2 s1 = unpackHalf2x16ToFloat(gs_l1[j]);
        // FP16 overflow or a bad sample: skipped, not spread
        if (!all(isfinite(s0)) || !all(isfinite(s1))) { continue; }
        sum_sh += s0 * wt;
        sum_l1 += s1 * wt;
        wsum += wt;
    }
    // rounded stochastically: part of the gather's history
    const uint3 nz = store_noise(uint3(uint2(out_p), 0u), NOISE_ROUND_GI_DENOISE + p.axis);
    const float4 sh = wsum > 0.0f ? sum_sh / wsum : unpack4(gs_sh[ci]);
    const float2 l1 = wsum > 0.0f ? sum_l1 / wsum : unpackHalf2x16ToFloat(gs_l1[ci]);
    getStorageImage(p.out_sh)[out_p] = round_half_stochastic(sh, noise_bytes(nz.x));
    getStorageImage(p.out_l1)[out_p] = float4(round_half_stochastic(l1, noise_bytes(nz.y).xy), 0.0f, 0.0f);
}
