// the screen GI's upscale + temporal (gi_screen.h): per full-res pixel 4 taps of the denoised gather (a Poisson set
// turned by a golden-angle step per frame, TAP_RADIUS gather texels around the pixel's place among this frame's picks;
// weighted by depth and geometric normal against the pixel), their light at the shading normal (E / pi) and towards the
// reflection (the specular ratio), the near-field obscurance and moving share. Blended into last frame's GI (bilinear,
// each tap tested against last frame's depth and geometric normal) over HISTORY_S seconds, DYN_S on movers and in
// proportion where the taps' rays saw one. A pixel no tap matches or without history is listed for
// cs_gi_upscale_fixup (the rare, heavy path out of the main pass): the taps and the history further around on its
// tangent plane (edges, thin things), then the probes, then the light beside it. Pre-exposed.
// REGIONS (regions.h): taps and history of the pixel's region only, the probes at its point in the world
import tau_brdf;
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_history;
import tau_irradiance;
import tau_lists;
import tau_noise;
import tau_probes;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(GiUpscaleParams, params);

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

// a surface's light out of the denoised gather
struct GatherTaps
{
    float4 e;
    float2 g;
    // the share of the taps whose ray saw a mover or a changed region
    float mv;
    // the taps' near-field obscurance (1: open), for the specular occlusion
    float ao;
    float w;

    [mutating]
    void add(uint4 texel, uint aux, float tw)
    {
        e += gather_e(texel) * tw;
        g += gather_g(texel) * tw;
        const float hit_t = aux_hit_t(aux);
        mv += (aux_src(aux) & TAU_GI_SRC_MOVING) != 0u ? tw : 0.0f;
        // a miss is open
        ao += (hit_t < 0.0f ? 1.0f : saturate(hit_t / TAU_GI_UPSCALE_AO_RADIUS)) * tw;
        w += tw;
    }
}

// the 5x5 texels around gc by the pixel's tangent plane, their normals loosely: a thin or bent surface the taps missed
GatherTaps wide_taps<let REGIONS : bool>(GiUpscaleParams p, int2 px, float depth, float3 ng, float2 gc, uint2 pick,
                                         uint region)
{
    GatherTaps t = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const float3 plane = history_plane(px, depth, ng, float2(px), depth);
    const int2 gsize = int2(gather_size(p.scale));
    for (int y = -2; y <= 2; ++y)
    {
        for (int x = -2; x <= 2; ++x)
        {
            const int2 gp = int2(round(gc)) + int2(x, y);
            if (any(gp < 0) || any(gp >= gsize)) { continue; }
            const uint2 full = min(uint2(gp) * p.scale + pick, globals.render_size - 1u);
            if (REGIONS && pixel_region(full) != region) { continue; }
            const uint4 texel = getStorageImageUint4(p.gather)[gp];
            const float d = guide_depth(texel.w);
            if (d <= 0.0f) { continue; }
            const float off = abs(dot(plane, float3(float2(full), 1.0f)) / d - 1.0f);
            t.add(texel, getStorageImageUint(p.aux)[gp],
                  saturate(1.0f - off * TAU_GI_UPSCALE_DEPTH_K) * saturate(dot(ng, guide_normal(texel.w))) *
                      exp2(-0.5f * float(x * x + y * y)));
        }
    }
    return t;
}

// the probes' light where no tap matches, pre-exposed
float3 probe_light<let REGIONS : bool>(int2 px, float3 pos, float3 n, float3 ng)
{
    GiData* gi = gi_data();
    float3 at = pos;
    float3 dir = n;
    float3 off = ng;
    if (REGIONS)
    {
        const RegionFrame f = region_frame(uint2(px));
        at = f.point(pos);
        dir = f.dir(n);
        off = f.dir(ng);
    }
    const float pick = noise_bytes(store_noise(uint3(uint2(px), 1u), NOISE_HIT_GATHER).x).x;
    return sample_irradiance_off(gi, at, off, dir, pick) * (globals.exposure / gi_world_exposure(gi));
}

// the specular's light over the diffuse's (curr, the light e at the shading normal n). Even light: 1. The slope m, over
// the light, is its directions' mean tangent: read as even light and one light of the share f at the tangent len / f,
// the higher the steeper the slope (a light near the horizon gives little of the diffuse's). WIDTH: that light's own
// size. Metals as in even light: their corners darkened
static const float LIGHT_TAN = 0.8f;
static const float LIGHT_TAN_STEEP = 2.0f;
static const float LIGHT_WIDTH = 0.09f;
// a new pixel's ratio starts from even light, worth this many frames: the slope of a few rays is noise
static const float RATIO_EVEN = 30.0f;
float specular_ratio(float4 e, float2 g, float3 curr, float3 n, float3 ng, float3 v, float2 rough_metal)
{
    const float lum = max(luminance(e.rgb), 1e-12f);
    const float3 m = float3(e.w, g) / lum;
    const float len = max(length(m), 1e-4f);
    const float f = len / (LIGHT_TAN + LIGHT_TAN_STEEP * len * len);
    const float3 l = normalize(ng + m / f);
    const float3 h = normalize(v + l);
    const float r2 = rough_metal.x * rough_metal.x;
    const float a2 = min(r2 * r2 + LIGHT_WIDTH, 1.0f);
    const float nv = max(dot(n, v), 1e-2f);
    const float nl = max(dot(n, l), 0.0f);
    const float2 amp = ltc_amplitude(sqrt(sqrt(a2)), nv);
    const float lobe = PI * ggx_d(saturate(dot(n, h)), a2) * smith_vis(nv, nl, a2) *
                       fresnel_schlick(DIELECTRIC_F0, saturate(dot(v, h))).x * nl / max(dot(ng, l), 1e-2f);
    const float one = min(lobe / lerp(amp.y, amp.x, DIELECTRIC_F0), TAU_GI_SPEC_RATIO_MAX);
    return lerp(1.0f, one, f * (1.0f - rough_metal.y)) * lum / max(luminance(curr), 0.1f * lum);
}

// FIXUP 0: true for a pixel without a matching tap or without history, to be listed; 1: looks further around for them,
// no tap even there: the probes, slowly at rest
bool upscale_pixel<let FIXUP : int, let REGIONS : bool>(GiUpscaleParams p, int2 px)
{
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    RWTexture2D<float4> gi_out = getStorageImage(p.gi_out);
    RWTexture2D<uint> side_out = getStorageImageUint(p.side_out);
    if (depth <= 0.0f)
    {
        gi_out[px] = 0.0f;
        const GiSide sky = { 1.0f, 1.0f, 0.0f };
        side_out[px] = gi_side_pack(sky, 0.0f);
        return false;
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
    GatherTaps t = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    // FIXUP: the taps' light whatever their surface, their count
    float4 around = 0.0f;
    for (uint i = 0; i < 4; ++i)
    {
        const int2 gp = clamp(int2(round(gc + mul(rot, POISSON[i]) * TAU_GI_UPSCALE_TAP_RADIUS)), int2(0), gsize - 1);
        const uint4 texel = getStorageImageUint4(p.gather)[gp];
        const uint guide = texel.w;
        const float d = guide_depth(guide);
        if (d <= 0.0f) { continue; }
        if (REGIONS && pixel_region(min(uint2(gp) * p.scale + pick, globals.render_size - 1u)) != region) { continue; }
        // the normals' cosine ^ 8; a floor on the first tap only: no match at all stays below the list's threshold
        const float c = saturate(dot(ng, guide_normal(guide)));
        const float c4 = c * c * c * c;
        const float w = saturate(1.0f - abs(depth / d - 1.0f) * TAU_GI_UPSCALE_DEPTH_K) * c4 * c4 +
                        (i == 0u ? 1e-4f : 0.0f);
        if (FIXUP == 1) { around += float4(gather_e(texel).rgb, 1.0f); }
        t.add(texel, getStorageImageUint(p.aux)[gp], w);
    }
    if (FIXUP == 1 && t.w <= 1e-3f) { t = wide_taps<REGIONS>(p, px, depth, ng, gc, pick, region); }
    const bool probes = FIXUP == 1 && t.w <= 1e-3f;
    float3 curr;
    float spec_ratio = 1.0f;
    if (t.w > 1e-3f)
    {
        const float4 e = t.e / t.w;
        const float2 g = t.g / t.w;
        t.mv /= t.w;
        t.ao /= t.w;
        curr = gather_evaluate(e, g, n);
        // through the same history as the diffuse
        spec_ratio = specular_ratio(e, g, curr, n, ng, v, getStorageImage(p.material)[px].rg);
    }
    else if (FIXUP == 0) { return true; }
    else
    {
        curr = probe_light<REGIONS>(px, pos, n, ng);
        // no probe sees it (a gap between things): the light beside it
        if (all(curr <= 0.0f)) { curr = around.rgb / max(around.w, 1.0f); }
    }
    // one bad sample never reaches the history
    if (!all(isfinite(curr)) || !isfinite(spec_ratio))
    {
        curr = 0.0f;
        spec_ratio = 1.0f;
    }

    float3 result = curr;
    float ratio = lerp(1.0f, spec_ratio, 1.0f / (1.0f + RATIO_EVEN));
    // probes alone: the first tap's light replaces them
    float count = probes ? 0.0f : 1.0f;
    float dyn = t.mv;
    float ao_res = t.w > 1e-3f ? t.ao : 1.0f;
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
        if (FIXUP == 1 && r.hw <= 1e-3f)
        {
            const PlaneGuide near = { getTexture(p.prev_depth), getStorageImage(p.prev_normal),
                                      history_plane(px, depth, ng, pp, last.expect), last.tol, ng };
            if (REGIONS)
            {
                history_near(region_guide(near, region, 1u, uint2(0u)), r, pp, int2(globals.render_size));
            }
            else { history_near(near, r, pp, int2(globals.render_size)); }
        }
        if (r.hw > 1e-3f)
        {
            float4 hist = r.hist / r.hw;
            const float3 hist_s = r.hist_s / r.hw;
            // last frame's exposure into this one's
            hist.rgb *= history_scale();
            dyn = lerp(hist_s.z, t.mv, 0.25f);
            // about a quarter of the rays on movers already gets the short history
            const float n_cap = last.mover ? p.n_dyn : lerp(p.n_max, min(p.n_dyn, p.n_max), saturate(dyn * 4.0f));
            const float n_prev = clamp(hist.a, 0.0f, n_cap - 1.0f);
            // fast image motion takes more of this frame
            const float2 mv_px = motion * float2(globals.render_size);
            const float mv2 = dot(mv_px, mv_px);
            float blend = saturate(1.0f / (n_prev + 1.0f) + TAU_GI_UPSCALE_MOTION_K * saturate(mv2));
            // at rest the probes come in slowly (their mean showed on narrow faces, but nothing wrong stays for
            // good), in motion they steady it
            const bool rest = probes && mv2 < 0.25f;
            if (rest && n_prev >= 1.0f) { blend = 0.02f; }
            // linear: a compressed blend darkens what varies, the more the brighter the exposure
            result = lerp(hist.rgb, curr, blend);
            ratio = lerp(hist_s.x, spec_ratio, blend / (1.0f + RATIO_EVEN * blend));
            ao_res = lerp(hist_s.y, ao_res, blend);
            count = rest ? n_prev : n_prev + 1.0f;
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
    // new here, or last frame's texel was another surface's (an edge under the jitter): done again. After the write: an
    // exit on the way costs every pixel 0.03 ms
    return FIXUP == 0 && count <= 1.0f && p.gi_in != TAU_BINDLESS_NONE;
}

// switch: REGIONS the view has regions
[shader("compute")]
[numthreads(TAU_GI_UPSCALE_GROUP, TAU_GI_UPSCALE_GROUP, 1)]
void cs_gi_upscale<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiUpscaleParams p = params;
    bool listed = false;
    if (all(tid.xy < globals.render_size)) { listed = upscale_pixel<0, REGIONS>(p, int2(tid.xy)); }
    const uint n = WaveActiveCountBits(listed);
    if (n == 0u) { return; }
    uint* list = (uint*)p.fixup;
    uint at = 0u;
    if (WaveIsFirstLane()) { at = list_grow(list, 0u, n, TAU_GI_FIXUP_GROUP); }
    at = WaveReadLaneFirst(at) + WavePrefixCountBits(listed);
    if (listed) { list[TAU_LIST_HEAD + at] = pack_px(tid.xy); }
}

// the listed pixels, indirect
[shader("compute")]
[numthreads(TAU_GI_FIXUP_GROUP, 1, 1)]
void cs_gi_upscale_fixup<let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID)
{
    const GiUpscaleParams p = params;
    uint* list = (uint*)p.fixup;
    const uint k = list_group(gid.xy) * TAU_GI_FIXUP_GROUP + gtid.x;
    if (k >= list_count(list, 0u)) { return; }
    upscale_pixel<1, REGIONS>(p, int2(unpack_px(list[TAU_LIST_HEAD + k])));
}
