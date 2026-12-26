// the directional occlusion (gi_occlusion.h), per texel of 1 / scale resolution at full-res pixel q x scale:
//   cs_gi_occlusion: a horizon search in the depth buffer (GTAO, Jimenez et al. 2016): 1 or 2 screen slices turned per
//     frame, TAU_GI_DO_STEPS depth samples to each side within TAU_GI_DO_RADIUS m, fading out over its last
//     1 - TAU_GI_DO_FADE. The cosine-weighted arc the horizons cover loses the light around the pixel, less what the
//     surfaces covering it send themselves (last frame's lit image; nothing where they face away). An occluder that
//     goes on past the radius loses nothing more than it does there: the gather's blur holds that already. Writes the
//     share left and the slice's open arc, and the guide (the texel's own pixel)
//   cs_gi_occlusion_temporal: a surface-weighted mean of this frame's search blended into the reprojected history as a
//     running average (1 / (1 + n)) up to n_max frames; history taps of another surface left out
// switch REGIONS (each): the view has regions (regions.h): samples, taps and history of the texel's region only
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_history;
import tau_math;
import tau_noise;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(GiOcclusionParams, params);

float clamped_acos(float x) { return acos(clamp(x, -1.0f, 1.0f)); }

int2 full_res_pixel(int2 q, uint scale) { return min(q * int(scale), int2(globals.render_size) - 1); }

// a slice's cosine-weighted arc between v and the signed angle h; gamma: the projected normal's
float slice_arc(float h, float gamma, float cos_g, float sin_g)
{ return 0.25f * (-cos(2.0f * h - gamma) + cos_g + 2.0f * h * sin_g); }

// last frame's lit image at a pixel's uv (luminance, at last frame's exposure)
float prev_luminance(uint prev_color, float2 uv)
{
    const int2 q = clamp(int2(uv * float2(globals.render_size)), int2(0), int2(globals.render_size) - 1);
    const float l = luminance(getTexture(prev_color).Load(int3(q, 0)).rgb);
    return isfinite(l) ? l : 0.0f;
}

[shader("compute")]
[numthreads(TAU_GI_DO_GROUP, TAU_GI_DO_GROUP, 1)]
void cs_gi_occlusion<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiOcclusionParams p = params;
    if (any(tid.xy >= occlusion_size(p.scale))) { return; }
    int2 px = full_res_pixel(int2(tid.xy), p.scale);
    Texture2D depth_tex = getTexture(p.depth);
    RWTexture2D<float4> normals = getStorageImage(p.normal);
    float depth = depth_tex.Load(int3(px, 0)).r;
    float4 nrm = normals[px];
    float3 ng = oct_decode(nrm.zw);
    getStorageImageUint(p.guide)[tid.xy] = depth > 0.0f ? guide_pack(depth, ng) : 0u;
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    // open
    raw[tid.xy] = float4(1.0f, 1.0f, 0.0f, 0.0f);
    if (depth <= 0.0f) { return; }
    const uint region = REGIONS ? pixel_region(uint2(px)) : 0u;
    // the search starts up to a texel away on the same surface, another pixel each frame: the history averages them.
    // From one fixed pixel a slanted edge's narrow shadow came and went with the distance to it
    const OcclusionSurface surface = occlusion_surface(px, depth, ng);
    const int2 o = int2(round((screen_noise_strided(tid.xy + 31u, NOISE_DO) * 2.0f - 1.0f) * float(p.scale)));
    for (uint i = 0; i < 2; ++i)
    {
        const int2 c = px + (i == 0u ? o : -o);
        if (any(c < 0) || any(c >= int2(globals.render_size))) { continue; }
        if (REGIONS && pixel_region(uint2(c)) != region) { continue; }
        const float cd = depth_tex.Load(int3(c, 0)).r;
        const float4 cn = normals[c];
        if (cd <= 0.0f || surface.weight(guide_pack(cd, oct_decode(cn.zw)), c) < 0.5f) { continue; }
        px = c;
        depth = cd;
        nrm = cn;
        ng = oct_decode(cn.zw);
        break;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_rel(uv, depth);
    const float3 n = oct_decode(nrm.xy);
    const float dist = length(pos);
    const float3 v = -pos / max(dist, 1e-6f);
    // a pixel's footprint at distance 1
    const float spread = 2.0f / (abs(globals.projection[1][1]) * float(globals.render_size.y));
    // capped as a share of the screen: the same at every resolution
    const float r_px =
        min(TAU_GI_DO_RADIUS / max(dist * spread, 1e-6f), TAU_GI_DO_MAX_HEIGHT * float(globals.render_size.y));
    // the radius below a pixel: nothing to resolve
    if (r_px < 1.0f) { return; }

    // the light around the pixel last frame (E / pi, luminance at last frame's exposure); unknown: 1, and occluders
    // facing the pixel send as much
    float around = 0.0f;
    float2 motion = 0.0f;
    if (p.prev_color != TAU_BINDLESS_NONE && p.prev_gi != TAU_BINDLESS_NONE)
    {
        motion = getStorageImage(p.motion)[px].xy;
        const float2 prev_uv = uv + motion;
        if (all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
        {
            around = luminance(getStorageImage(p.prev_gi)[int2(prev_uv * float2(globals.render_size))].rgb);
            if (!isfinite(around)) { around = 0.0f; }
        }
    }
    const bool known = around > 0.0f;
    if (!known) { around = 1.0f; }

    // x: the slices' turn, y: the steps' jitter
    const float2 u = screen_noise(tid.xy, NOISE_DO);
    // the share left and the open arc, both cosine-weighted: the open arc depends on the turn, its mean over the turns
    // is exactly 1 (the temporal takes its noise away by that)
    float left = 0.0f;
    float opened = 0.0f;
    for (uint s = 0; s < p.slices; ++s)
    {
        const float phi = (float(s) + u.x) * PI / float(p.slices);
        const float2 d2 = float2(cos(phi), sin(phi));
        // the slice's axis: the screen direction at this depth, orthogonal to the view vector
        const float3 px1 = world_rel(uv + d2 * globals.inv_render_size, depth) - pos;
        const float3 x = normalize(px1 - v * dot(px1, v));
        const float3 ax = cross(x, v);
        // the normal projected into the slice
        const float3 np = n - ax * dot(n, ax);
        const float len = length(np);
        if (len < 1e-4f) { continue; }
        const float cos_g = clamp(dot(np / len, v), -1.0f, 1.0f);
        const float gamma = (dot(np, x) >= 0.0f ? 1.0f : -1.0f) * clamped_acos(cos_g);
        const float sin_g = sin(gamma);
        const float open_arc = cos_g + gamma * sin_g;
        float lost = 0.0f;
        for (uint side = 0; side < 2; ++side)
        {
            const float2 dir = side == 0u ? -d2 : d2;
            // the hemisphere's edge; the -x side as a negative angle from v
            const float edge = gamma + (side == 0u ? -0.5f : 0.5f) * PI;
            // the horizon as its cosine to v (-1: nothing above), faded and as it is
            float h_cos = -1.0f;
            float h_max = -1.0f;
            // the arc still open, what the covered part sends
            const float full = slice_arc(edge, gamma, cos_g, sin_g);
            float open = full;
            float sent = 0.0f;
            for (uint k = 0; k < TAU_GI_DO_STEPS; ++k)
            {
                const float t = (float(k) + frac(u.y + float(k) * 0.618034f)) / float(TAU_GI_DO_STEPS);
                const float2 sp = float2(px) + 0.5f + dir * max(t * t * r_px, 1.0f + float(k));
                if (any(sp < 0.0f) || any(sp >= float2(globals.render_size))) { break; }
                const int2 sq = int2(sp);
                if (REGIONS && pixel_region(uint2(sq)) != region) { continue; }
                const float sd = depth_tex.Load(int3(sq, 0)).r;
                if (sd <= 0.0f) { continue; }
                // at the pixel's centre, where the depth is
                const float2 suv = (float2(sq) + 0.5f) * globals.inv_render_size;
                const float3 h = world_rel(suv, sd) - pos;
                const float hl = max(length(h), 1e-6f);
                // the surface itself
                if (dot(h, ng) <= TAU_GI_DO_PLANE_SIN * hl) { continue; }
                const float c = dot(h, v) / hl;
                const float w = saturate((1.0f - hl / TAU_GI_DO_RADIUS) / (1.0f - TAU_GI_DO_FADE));
                if (w > 0.0f) { h_max = max(h_max, c); }
                const float hc = lerp(-1.0f, c, w);
                if (hc <= h_cos) { continue; }
                h_cos = hc;
                const float a = clamped_acos(hc);
                const float now = slice_arc(side == 0u ? max(-a, edge) : min(a, edge), gamma, cos_g, sin_g);
                if (now >= open) { continue; }
                if (dot(oct_decode(normals[sq].zw), h) < -TAU_GI_DO_FACING * hl)
                {
                    const float l = known ? prev_luminance(p.prev_color, suv + motion) : around;
                    sent += (open - now) * min(l, around);
                }
                open = now;
            }
            const float covered = full - open;
            if (covered <= 0.0f) { continue; }
            // what the neighbourhood sees there: the occluder where it goes on past the radius as high, else the light
            // around. Looked up at 2.5 to 3.5 radii, before the screen's border
            const float2 room = (select(dir > 0.0f, float2(globals.render_size) - 1.0f, 0.0f) - float2(px)) /
                                select(abs(dir) > 1e-4f, dir, 1e-4f);
            const float ft = min(r_px * (2.5f + u.y), min(abs(room.x), abs(room.y)));
            const float2 fp = float2(px) + 0.5f + dir * ft;
            const bool seen = ft > 1.25f * r_px;
            // the border is too near to see it: one that sends light goes on
            float there = seen || sent <= 0.0f ? around : sent / covered;
            if (seen && all(fp >= 0.0f) && all(fp < float2(globals.render_size)))
            {
                const int2 fq = int2(fp);
                const float fd = depth_tex.Load(int3(fq, 0)).r;
                if (fd > 0.0f && (!REGIONS || pixel_region(uint2(fq)) == region))
                {
                    const float2 fuv = (float2(fq) + 0.5f) * globals.inv_render_size;
                    const float3 h = world_rel(fuv, fd) - pos;
                    const float hl = max(length(h), 1e-6f);
                    if (dot(h, v) >= (h_max - 0.05f) * hl &&
                        dot(oct_decode(normals[fq].zw), h) < -TAU_GI_DO_FACING * hl)
                    {
                        there = known ? min(prev_luminance(p.prev_color, fuv + motion), around) : around;
                    }
                }
            }
            lost += max(there * covered - sent, 0.0f) / around;
        }
        left += len * (open_arc - lost);
        opened += len * open_arc;
    }
    raw[tid.xy] = float4(left, opened, 0.0f, 0.0f) / float(p.slices);
}

// a new surface's mean of the texels around counts as this many of its own
static const float YOUNG_AROUND = 4.0f;

// last frame's visibility and frame count
struct OcclusionHistory : IHistoryRead
{
    RWTexture2D<float4> hist;
    float hv;
    float hn;
    float hw;

    [mutating]
    void add(int2 q, float w)
    {
        const float2 h = hist[q].xy;
        hv += h.x * w;
        hn += h.y * w;
        hw += w;
    }
}

[shader("compute")]
[numthreads(TAU_GI_DO_GROUP, TAU_GI_DO_GROUP, 1)]
void cs_gi_occlusion_temporal<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const GiOcclusionParams p = params;
    const int2 size = int2(occlusion_size(p.scale));
    if (any(int2(tid.xy) >= size)) { return; }
    const int2 q = int2(tid.xy);
    RWTexture2D<uint> guide = getStorageImageUint(p.guide);
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    RWTexture2D<float4> hist_out = getStorageImage(p.hist_out);
    const uint g0 = guide[q];
    if (g0 == 0u)
    {
        hist_out[q] = float4(1.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const int2 px = full_res_pixel(q, p.scale);
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 ng = guide_normal(g0);
    const OcclusionSurface surface = occlusion_surface(px, guide_depth(g0), ng);
    const uint region = REGIONS ? pixel_region(uint2(px)) : 0u;
    // frames behind this one (0: a new surface)
    float n = 0.0f;
    float last_vis = -1.0f;
    if (p.hist_in != TAU_BINDLESS_NONE)
    {
        // full precision for the reprojection
        const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
        const float3 pos = globals.camera_pos.xyz + world_rel(uv, depth);
        const float2 motion = getStorageImage(p.motion)[px].xy;
        const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
        const float expect = pclip.z / pclip.w;
        // texel q holds pixel q x scale (centre q x scale + 0.5): a still camera reads its own texel
        const float2 hp = history_pixel(uv, motion) / float(p.scale);
        const GuideHistory last = { getStorageImageUint(p.prev_guide), expect, TAU_GI_DO_DEPTH_REL, ng };
        OcclusionHistory r = { getStorageImage(p.hist_in), 0.0f, 0.0f, 0.0f };
        if (REGIONS) { history_fetch(region_guide(last, region, p.scale, uint2(0u)), r, hp, size); }
        else { history_fetch(last, r, hp, size); }
        if (r.hw <= 1e-3f)
        {
            if (REGIONS) { history_near(region_guide(last, region, p.scale, uint2(0u)), r, hp, size); }
            else { history_near(last, r, hp, size); }
        }
        if (r.hw > 1e-3f)
        {
            n = min(r.hn / r.hw + 1.0f, p.n_max);
            last_vis = r.hv / r.hw;
        }
    }
    // this frame's sample: the texels around, more of them for a new surface; the centre always counts
    const int radius = n < TAU_GI_DO_YOUNG ? TAU_GI_DO_YOUNG_R : 1;
    float2 sum = 0.0f;
    float wsum = 0.0f;
    // the texels' mean whatever their surface, their count
    float3 around = 0.0f;
    for (int y = -radius; y <= radius; ++y)
    {
        for (int x = -radius; x <= radius; ++x)
        {
            const int2 t = q + int2(x, y);
            if (any(t < 0) || any(t >= size)) { continue; }
            const int2 tpx = full_res_pixel(t, p.scale);
            const uint tg = guide[t];
            const float2 s = raw[t].rg;
            float w = (x == 0 && y == 0) ? 1.0f : surface.weight(tg, tpx);
            if (REGIONS && pixel_region(uint2(tpx)) != region) { w = 0.0f; }
            sum += s * w;
            wsum += w;
            if (tg != 0u) { around += float3(s, 1.0f); }
        }
    }
    // new and too small for a mean of its own: from what is around, one sample alone flashed black
    if (n < TAU_GI_DO_YOUNG)
    {
        sum += around.xy / around.z * YOUNG_AROUND;
        wsum += YOUNG_AROUND;
    }
    sum /= wsum;
    if (last_vis < 0.0f) { last_vis = saturate(sum.x / max(sum.y, 0.1f)); }
    // the open arc's known mean takes its noise away, the more the opener the pixel (a covered side's arc does not vary
    // with it); by the history's visibility: this frame's own would bias it
    float vis = sum.x + saturate(1.7f * last_vis - 0.7f) * (1.0f - sum.y);
    vis = lerp(last_vis, vis, 1.0f / (1.0f + n));
    // rounded stochastically: the running average's small steps survive the half float
    const float u = noise_bytes(store_noise(uint3(uint2(q), 0u), NOISE_ROUND_DO).x).x;
    hist_out[q] = float4(round_half_stochastic(vis, u), n, 0.0f, 0.0f);
}
