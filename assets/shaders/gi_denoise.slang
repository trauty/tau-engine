// the screen GI's denoise (gi_screen.h): a separable bilateral Gaussian over the gather's texels (GatherTexel), one
// axis per dispatch. Each 64-wide group loads its line and an apron of the largest radius into groupshared, then
// filters; weights: Gaussian x geometric normal, floored, x the tap's distance from the centre's tangent plane over its
// depth (coplanar taps weigh the same at any distance and slant), x a world-space Gaussian of the tap's distance
// (WORLD_SIGMA m: a screen footprint grows with distance and would take in what the centre does not see, the ground
// outside an enclosure's mouth), narrowed to `settled` of it for a texel with history (the recursion compounds each
// frame's spread: a dark enclosure took in its lit mouth), x its frames of history, the whole balanced around the
// centre (in a turn the history grows across the screen: every blur leaned towards its older side and the light trailed
// behind its surface). Neighbours are not weighted by their own hit distance: that ties the weight to the sample's
// value and biases corners dark. REGIONS: taps of the texel's region only (regions.h; its id beside the normal)
import tau_gi_screen;
import tau_globals;
import tau_noise;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(GiDenoiseParams, params);

// a tap counts by its frames of history, this many at most: a texel just uncovered leans on settled neighbours
static const float MAX_COUNT = 19.0f;
// the least share of the side of the kernel that outweighs the other
static const float SIDE_MIN = 0.4f;
// the Gaussian x normal weight at least, log2(0.04)
static const float LOG2_FLOOR = -4.643856f;
static const uint TILE = TAU_GI_DENOISE_GROUP + 2u * TAU_GI_DENOISE_MAX_RADIUS;
// a line's texels: GatherTexel's halves, the pick's linear depth (0: none, past the screen's edge, a
// bad sample), its geometric normal | its frames of history + 1 | REGIONS: its pick's region
groupshared uint3 gs_texel[TILE];
groupshared float gs_depth[TILE];
groupshared uint2 gs_normal[TILE];
// the rays' mean, how far off chance alone may put it (squared)
groupshared float2 gs_light[TILE];

// the variance of the mean, more for few frames; the neighbours mixed in lower it with the frames
float2 light_tolerance(GiLight l)
{
    if (l.frames <= 0.0f) { return float2(0.0f, 1e20f); }
    const float few = TAU_GI_LIGHT_YOUNG_FRAMES / l.frames;
    const float var = l.dev * l.dev * (1.0f + few * few) / (l.frames * (1.0f + TAU_GI_LIGHT_SPREAD * 1.25f * l.frames));
    return float2(l.mean, TAU_GI_LIGHT_K * var + TAU_GI_LIGHT_FLOOR * l.mean * l.mean + 1e-20f);
}

int2 to_texel(uint axis, uint along, uint across) { return axis == 0u ? int2(along, across) : int2(across, along); }

[shader("compute")]
[numthreads(TAU_GI_DENOISE_GROUP, 1, 1)]
void cs_gi_denoise<let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID)
{
    const GiDenoiseParams p = params;
    const uint2 gsize = gather_size(p.scale);
    const uint length = p.axis == 0u ? gsize.x : gsize.y;
    const uint across = gid.y;
    const int base = int(gid.x * TAU_GI_DENOISE_GROUP) - int(TAU_GI_DENOISE_MAX_RADIUS);
    const uint2 pick = gather_pick(p.scale, globals.noise_frame);

    for (uint i = gtid.x; i < TILE; i += TAU_GI_DENOISE_GROUP)
    {
        const int a = base + int(i);
        // taps past the screen's edge are left out, not copies of the edge texel: a copy gave a just-revealed edge
        // texel up to half the kernel's weight, and a turn's leading edge is always at a border
        if (a < 0 || a >= int(length))
        {
            gs_depth[i] = 0.0f;
            continue;
        }
        const int2 gp = to_texel(p.axis, uint(a), across);
        const uint4 texel = getStorageImageUint4(p.gather_in)[gp];
        gs_texel[i] = texel.xyz;
        const float d = guide_depth(texel.w);
        // FP16 overflow or a bad sample: skipped, not spread
        const bool good = d > 0.0f && all(isfinite(gather_e(texel))) && all(isfinite(gather_g(texel)));
        gs_depth[i] = good ? view_depth(d) : 0.0f;
        const float3 n = guide_normal(texel.w);
        uint tag = uint(min(aux_age(getStorageImageUint(p.aux)[gp]), MAX_COUNT)) + 1u;
        if (REGIONS) { tag |= pixel_region(min(uint2(gp) * p.scale + pick, globals.render_size - 1u)) << 8u; }
        gs_light[i] = light_tolerance(gi_light_unpack(getStorageImageUint4(p.light)[gp].xy));
        gs_normal[i] = uint2(packHalf2x16(n.xy), packHalf2x16(float2(n.z, 0.0f)) | (tag << 16u));
    }
    GroupMemoryBarrierWithGroupSync();

    const uint along = gid.x * TAU_GI_DENOISE_GROUP + gtid.x;
    if (along >= length || across >= (p.axis == 0u ? gsize.y : gsize.x)) { return; }
    const int2 out_p = to_texel(p.axis, along, across);
    const uint ci = gtid.x + TAU_GI_DENOISE_MAX_RADIUS;
    const uint4 texel0 = getStorageImageUint4(p.gather_in)[out_p];
    const float z0 = gs_depth[ci];
    if (z0 <= 0.0f)
    {
        getStorageImageUint4(p.gather_out)[out_p] = uint4(0u, 0u, 0u, texel0.w);
        return;
    }
    const float3 n0 = guide_normal(texel0.w);
    const uint region0 = gs_normal[ci].y >> 24u;
    const float sigma = max(0.5f, float(p.radius) * TAU_GI_DENOISE_SIGMA);
    const float age = aux_age(getStorageImageUint(p.aux)[out_p]);
    const float settled = saturate(age / float(TAU_GI_YOUNG_FRAMES));
    // a texel with little history has few samples behind it: the Gaussian's tails too for now
    int radius = int(lerp(float(p.young_radius), float(p.radius), settled) + 0.5f);
    // the normal test tightens with history; without any every neighbour's normal counts (one ray says little), the
    // depth test still holds
    const float normal_exp = age >= 1.0f ? min(float(TAU_GI_DENOISE_NORMAL_CAP), age + 1.0f) : 0.0f;

    // the world limit: a tap 3.5 sigma away weighs nothing, the loop ends there; log2(e) / (2 sigma^2)
    const float world_sigma = TAU_GI_DENOISE_WORLD_SIGMA * lerp(1.0f, p.settled, settled);
    const float texel_m = z0 * float(p.scale) * 2.0f / (abs(globals.projection[1][1]) * float(globals.render_size.y));
    radius = min(radius, int(min(ceil(3.5f * world_sigma / texel_m), float(TAU_GI_DENOISE_MAX_RADIUS))));
    const float world_k = 0.7213475f / (world_sigma * world_sigma);

    // tap k's pick lies at (r + k dr) z from the eye (r at view depth 1): from the centre's it is r (z - z0) + dr k z,
    // so the taps' weights need no positions, only scalars
    const float3 r = unproject_rel((float2(uint2(out_p) * p.scale + pick) + 0.5f) * globals.inv_render_size, 1.0f).xyz;
    const float2 texel_ndc = 2.0f * float(p.scale) * globals.inv_render_size;
    const float2 step_ndc = p.axis == 0u ? float2(texel_ndc.x, 0.0f) : float2(0.0f, texel_ndc.y);
    const float3 dr = mul(globals.inv_view_proj_rel, float4(step_ndc, 0.0f, 0.0f)).xyz;
    const float plane_k = TAU_GI_DENOISE_DEPTH_K / z0;
    const float plane_r = dot(n0, r) * plane_k;
    const float plane_dr = dot(n0, dr) * plane_k;
    const float world_rr = dot(r, r) * world_k;
    const float world_rd = 2.0f * dot(r, dr) * world_k;
    const float world_dd = dot(dr, dr) * world_k;
    const float gauss_k = 0.7213475f / (sigma * sigma);
    const float2 light0 = gs_light[ci];

    // the centre's own weight, then either side's sums
    float4 sum_e = float4(unpackHalf2x16ToFloat(gs_texel[ci].x), unpackHalf2x16ToFloat(gs_texel[ci].y));
    float2 sum_g = unpackHalf2x16ToFloat(gs_texel[ci].z);
    const float w0 = float((gs_normal[ci].y >> 16u) & 0xFFu);
    float4 side_e[2] = { 0.0f, 0.0f };
    float2 side_g[2] = { 0.0f, 0.0f };
    // weights, weights x distance
    float2 side_w[2] = { 0.0f, 0.0f };
    [unroll]
    for (uint side = 0; side < 2; ++side)
    {
        const int dir = side == 0u ? -1 : 1;
        for (int i = 1; i <= radius; ++i)
        {
            const int k = i * dir;
            const uint j = uint(int(ci) + k);
            const float z = gs_depth[j];
            if (z <= 0.0f) { continue; }
            const uint2 nt = gs_normal[j];
            if (REGIONS && nt.y >> 24u != region0) { continue; }
            const float dz = z - z0;
            const float kz = float(k) * z;
            const float3 nj = float3(unpackHalf2x16ToFloat(nt.x), unpackHalf2x16ToFloat(nt.y).x);
            // one exp2 for every weight: the Gaussian x normal, floored (only for taps on the centre's plane), the
            // plane, the world Gaussian, the light's edges
            const float base_w =
                max(normal_exp * log2(max(dot(n0, nj), 1e-6f)) - float(k * k) * gauss_k, LOG2_FLOOR);
            const float dl = gs_light[j].x - light0.x;
            const float wt = exp2(base_w - dl * dl / (gs_light[j].y + light0.y) - abs(plane_r * dz + plane_dr * kz) -
                                  (world_rr * dz * dz + world_rd * dz * kz + world_dd * kz * kz)) *
                             float((nt.y >> 16u) & 0xFFu);
            const uint3 s = gs_texel[j];
            side_e[side] += float4(unpackHalf2x16ToFloat(s.x), unpackHalf2x16ToFloat(s.y)) * wt;
            side_g[side] += unpackHalf2x16ToFloat(s.z) * wt;
            side_w[side] += float2(wt, wt * float(i));
        }
    }
    // the farther reaching side down until the taps' mean lies on the centre, to SIDE_MIN at least
    const float a = clamp(side_w[1].y / max(side_w[0].y, 1e-20f), SIDE_MIN, 1.0f);
    const float b = clamp(side_w[0].y / max(side_w[1].y, 1e-20f), SIDE_MIN, 1.0f);
    sum_e = sum_e * w0 + side_e[0] * a + side_e[1] * b;
    sum_g = sum_g * w0 + side_g[0] * a + side_g[1] * b;
    const float wsum = w0 + side_w[0].x * a + side_w[1].x * b;
    // rounded stochastically: part of the gather's history
    const uint3 nz = store_noise(uint3(uint2(out_p), 0u), NOISE_ROUND_GI_DENOISE + p.axis);
    const float inv = 1.0f / max(wsum, 1e-20f);
    const GatherTexel t = { round_half_stochastic(sum_e * inv, noise_bytes(nz.x)),
                            round_half_stochastic(sum_g * inv, noise_bytes(nz.y).xy), texel0.w };
    getStorageImageUint4(p.gather_out)[out_p] = gather_pack(t);
}
