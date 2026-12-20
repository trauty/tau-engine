// the screen GI's upscale + temporal (gi_screen.h): per full-res pixel 4 taps of the denoised gather (a Poisson set
// turned by a golden-angle step per frame, TAP_RADIUS gather texels around the pixel's place among this frame's picks;
// weighted by depth and geometric normal against the pixel), its luma SH at the shading normal (E / pi) and towards
// the reflection (the specular ratio), the taps' near-field obscurance and moving share. Blended into last frame's GI
// (bilinear, each tap tested against last frame's depth and geometric normal) over HISTORY_S seconds, DYN_S on movers
// and in proportion where the taps' rays saw one, in a compressed space (x / (1 + max)) where a bright outlier weighs
// less. A pixel no tap matches is listed for cs_gi_upscale_fixup, which takes the probes there instead (the rare,
// heavy path out of the main pass). Pre-exposed. REGIONS (regions.h): taps and history of the pixel's region only, the
// probes at its point in the world
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_history;
import tau_irradiance;
import tau_noise;
import tau_probes;
import tau_regions;
import tau_sampling;
import tau_view;

#include "tau/rhi/shader_shared.h"

static const float2 POISSON[4] = { float2(-0.49f, -0.71f), float2(0.83f, -0.28f), float2(-0.62f, 0.58f),
                                   float2(0.37f, 0.86f) };

// last frame's full-res GI and its side word
struct UpscaleHistory : IHistoryRead
{
    RWTexture2D<float4> gi;
    RWTexture2D<uint> side;
    float4 hist;
    // spec ratio, obscurance, moving share
    float3 hist_s;
    float hw;

    [mutating]
    void add(int2 q, float w)
    {
        hist += gi[q] * w;
        const GiSide s = gi_side_unpack(side[q]);
        hist_s += float3(s.spec_ratio, s.ao, s.dyn) * w;
        hw += w;
    }
}

// FIXUP 0: a pixel without a matching tap goes to the list; 1: it takes the probes
void upscale_pixel<let FIXUP : int, let REGIONS : bool>(GiUpscaleParams p, int2 px)
{
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    RWTexture2D<float4> gi_out = getStorageImage(p.gi_out);
    RWTexture2D<uint> side_out = getStorageImageUint(p.side_out);
    if (depth <= 0.0f)
    {
        gi_out[px] = 0.0f;
        const GiSide sky = { 1.0f, 1.0f, 0.0f };
        side_out[px] = gi_side_pack(sky, 0.0f);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 rel = world_rel(uv, depth);
    const float3 pos = globals.camera_pos.xyz + rel;
    const float3 v = normalize(-rel);
    const float4 nrm = getStorageImage(p.normal)[px];
    // normal-mapped: the detail stays
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);

    // the taps, in gather texels around the pixel: texel q holds this frame's pick q x scale + pick
    const int2 gsize = int2(gather_size(p.scale));
    const float scale = float(p.scale);
    const uint2 pick = gather_pick(p.scale, globals.noise_frame);
    const float2 gc = (float2(px) - float2(pick)) / scale;
    const uint region = REGIONS ? pixel_region(uint2(px)) : 0u;
    const float ang = frac(float(globals.noise_frame % 64u) / 1.618f) * PI;
    const float2x2 rot = float2x2(cos(ang), -sin(ang), sin(ang), cos(ang));
    float4 sh = 0.0f;
    float2 l1 = 0.0f;
    float wsum = 0.0f;
    // the share of the taps whose ray saw a mover or a changed region
    float mv = 0.0f;
    // the taps' near-field obscurance (1: open), for the specular occlusion
    float ao = 0.0f;
    for (uint i = 0; i < 4; ++i)
    {
        const int2 gp = clamp(int2(round(gc + mul(rot, POISSON[i]) * TAU_GI_UPSCALE_TAP_RADIUS)), int2(0), gsize - 1);
        const uint guide = getStorageImageUint(p.guide)[gp];
        const float d = guide_depth(guide);
        if (d <= 0.0f) { continue; }
        if (REGIONS && pixel_region(min(uint2(gp) * p.scale + pick, globals.render_size - 1u)) != region) { continue; }
        // a floor on the first tap only: no match at all stays below the list's threshold
        const float w = saturate(1.0f - abs(depth / d - 1.0f) * TAU_GI_UPSCALE_DEPTH_K) *
                            pow(saturate(dot(ng, guide_normal(guide))), TAU_GI_UPSCALE_NORMAL_POW) +
                        (i == 0u ? 1e-4f : 0.0f);
        sh += getStorageImage(p.sh)[gp] * w;
        l1 += getStorageImage(p.l1)[gp].xy * w;
        const uint aux = getStorageImageUint(p.aux)[gp];
        const float hit_t = aux_hit_t(aux);
        mv += aux_src(aux) >= TAU_GI_SRC_MOVING ? w : 0.0f;
        // a miss is open
        ao += (hit_t < 0.0f ? 1.0f : saturate(hit_t / TAU_GI_UPSCALE_AO_RADIUS)) * w;
        wsum += w;
    }
    float3 curr;
    float spec_ratio = 1.0f;
    if (wsum > 1e-3f)
    {
        sh /= wsum;
        l1 /= wsum;
        mv /= wsum;
        ao /= wsum;
        curr = sh_luma_irradiance_over_pi(sh, l1, n);
        // the specular's light: the GI turned towards the reflection by the SH's luminance there over at n,
        // bounded, fading to 1 with the roughness; through the same history as the diffuse
        const float roughness = getStorageImage(p.material)[px].r;
        const float at_r = luminance(sh_luma_irradiance_over_pi(sh, l1, reflect(-v, n)));
        spec_ratio = lerp(clamp(at_r / max(luminance(curr), 1e-4f), 0.0f, 2.0f), 1.0f, roughness);
    }
    else if (FIXUP == 0)
    {
        uint* list = (uint*)p.fixup;
        uint k;
        InterlockedAdd(list[3], 1u, k);
        if (k % TAU_GI_FIXUP_GROUP == 0u) { InterlockedAdd(list[0], 1u); }
        if (k == 0u)
        {
            list[1] = 1u;
            list[2] = 1u;
        }
        list[TAU_GI_FIXUP_HEADER + k] = uint(px.x) | uint(px.y) << 16;
        return;
    }
    else
    {
        GiData* gi = gi_data();
        if (REGIONS)
        {
            const RegionFrame f = region_frame(uint2(px));
            curr = sample_irradiance(gi, f.point(pos), f.dir(n), f.dir(v)) * (globals.exposure / gi_world_exposure(gi));
        }
        else { curr = sample_irradiance(gi, pos, n, v) * (globals.exposure / gi_world_exposure(gi)); }
    }
    // one bad sample never reaches the history
    if (!all(isfinite(curr)) || !isfinite(spec_ratio))
    {
        curr = 0.0f;
        spec_ratio = 1.0f;
    }

    float3 result = curr;
    float ratio = spec_ratio;
    float count = 1.0f;
    float dyn = mv;
    float ao_res = wsum > 1e-3f ? ao : 1.0f;
    if (p.gi_in != TAU_BINDLESS_NONE)
    {
        const float2 motion = getStorageImage(p.motion)[px].xy;
        const GiHistory last = gi_history(pos, motion);
        const float2 pp = history_pixel(uv, motion);
        UpscaleHistory r = { getStorageImage(p.gi_in), getStorageImageUint(p.side_in), 0.0f, 0.0f, 0.0f };
        if (REGIONS)
        {
            history_fetch(region_guide(gi_history_guide(p.prev_depth, p.prev_normal, last, ng), region, 1u, uint2(0u)),
                          r, pp, int2(globals.render_size));
        }
        else
        {
            history_fetch(gi_history_guide(p.prev_depth, p.prev_normal, last, ng), r, pp, int2(globals.render_size));
        }
        if (r.hw > 1e-3f)
        {
            float4 hist = r.hist / r.hw;
            const float3 hist_s = r.hist_s / r.hw;
            // last frame's exposure into this one's
            hist.rgb *= history_scale();
            dyn = lerp(hist_s.z, mv, 0.25f);
            // about a quarter of the rays on movers already gets the short history
            const float n_cap = last.mover ? p.n_dyn : lerp(p.n_max, min(p.n_dyn, p.n_max), saturate(dyn * 4.0f));
            const float n_prev = clamp(hist.a, 0.0f, n_cap - 1.0f);
            // fast image motion takes more of this frame
            const float2 mv_px = motion * float2(globals.render_size);
            const float blend =
                saturate(1.0f / (n_prev + 1.0f) + TAU_GI_UPSCALE_MOTION_K * saturate(dot(mv_px, mv_px)));
            const float3 h = hist.rgb / (1.0f + max(hist.r, max(hist.g, hist.b)));
            const float3 c = curr / (1.0f + max(curr.r, max(curr.g, curr.b)));
            const float3 m = lerp(h, c, blend);
            result = m / max(1.0f - max(m.r, max(m.g, m.b)), 1e-4f);
            ratio = lerp(hist_s.x, spec_ratio, blend);
            ao_res = lerp(hist_s.y, ao_res, blend);
            count = n_prev + 1.0f;
        }
    }
    if (any(isnan(result)) || !isfinite(ratio))
    {
        result = curr;
        ratio = spec_ratio;
    }
    // rounded stochastically: a small blend's step survives the half floats
    const uint3 nz = store_noise(uint3(uint2(px), 0u), NOISE_ROUND_GI_SCREEN);
    const float4 u = noise_bytes(nz.x);
    gi_out[px] = float4(round_half_stochastic(result, u.xyz), count);
    const GiSide side = { ratio, isfinite(ao_res) ? ao_res : 1.0f, dyn };
    side_out[px] = gi_side_pack(side, float2(u.w, noise_bytes(nz.y).x));
}

// switch: REGIONS the view has regions
[shader("compute")]
[numthreads(TAU_GI_UPSCALE_GROUP, TAU_GI_UPSCALE_GROUP, 1)]
void cs_gi_upscale<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiUpscaleParams p = getBufferAs<GiUpscaleParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    upscale_pixel<0, REGIONS>(p, int2(tid.xy));
}

// the listed pixels, indirect
[shader("compute")]
[numthreads(TAU_GI_FIXUP_GROUP, 1, 1)]
void cs_gi_upscale_fixup<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiUpscaleParams p = getBufferAs<GiUpscaleParams>(pc.object_buffer)[0];
    uint* list = (uint*)p.fixup;
    if (tid.x >= list[3]) { return; }
    const uint v = list[TAU_GI_FIXUP_HEADER + tid.x];
    upscale_pixel<1, REGIONS>(p, int2(v & 0xFFFFu, v >> 16));
}
