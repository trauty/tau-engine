// the directional occlusion (gi_occlusion.h), per texel of 1 / scale resolution at full-res pixel q x scale:
//   cs_gi_occlusion: a horizon search in the depth buffer (GTAO, Jimenez et al. 2016): 1 or 2 screen slices turned per
//     frame, TAU_GI_DO_STEPS depth samples to each side within TAU_GI_DO_RADIUS m, fading out between half and all of
//     it; the cosine-weighted visible arc between the horizons is the visibility (1: open). Writes the guide
//   cs_gi_occlusion_temporal: a depth / normal weighted 3x3 of this frame's search blended into the reprojected
//     history as a running average (1 / (1 + n)) up to n_max frames; history taps of another surface left out
//   cs_gi_occlusion_filter: a separable depth / normal weighted Gaussian, wide where few frames are behind a texel and
//     narrowing with the count; the y pass writes the visibility the lighting reads
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_noise;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

float clamped_acos(float x) { return acos(clamp(x, -1.0f, 1.0f)); }

// camera-relative position at a full-res uv and device depth
float3 rel_pos(float2 uv, float d)
{
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
    return w.xyz / w.w;
}

int2 full_res_pixel(int2 q, uint scale) { return min(q * int(scale), int2(globals.render_size) - 1); }

[shader("compute")]
[numthreads(TAU_GI_DO_GROUP, TAU_GI_DO_GROUP, 1)]
void cs_gi_occlusion(uint3 tid: SV_DispatchThreadID)
{
    const GiOcclusionParams p = getBufferAs<GiOcclusionParams>(pc.object_buffer)[0];
    if (any(tid.xy >= occlusion_size(p.scale))) { return; }
    const int2 px = full_res_pixel(int2(tid.xy), p.scale);
    Texture2D depth_tex = getTexture(p.depth);
    const float depth = depth_tex.Load(int3(px, 0)).r;
    const float4 nrm = getStorageImage(p.normal)[px];
    getStorageImageUint(p.guide)[tid.xy] = depth > 0.0f ? guide_pack(depth, oct_decode(nrm.zw)) : 0u;
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    if (depth <= 0.0f)
    {
        raw[tid.xy] = 1.0f;
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = rel_pos(uv, depth);
    const float3 n = oct_decode(nrm.xy);
    const float dist = length(pos);
    const float3 v = -pos / max(dist, 1e-6f);
    // a pixel's footprint at distance 1
    const float spread = 2.0f / (abs(globals.projection[1][1]) * float(globals.render_size.y));
    const float r_px = min(TAU_GI_DO_RADIUS / max(dist * spread, 1e-6f), TAU_GI_DO_MAX_PX);
    // the radius below a pixel: nothing to resolve
    if (r_px < 1.0f)
    {
        raw[tid.xy] = 1.0f;
        return;
    }
    // x: the slices' turn, y: the steps' jitter
    const float2 u = screen_noise(tid.xy, NOISE_DO);
    float vis = 0.0f;
    for (uint s = 0; s < p.slices; ++s)
    {
        const float phi = (float(s) + u.x) * PI / float(p.slices);
        const float2 d2 = float2(cos(phi), sin(phi));
        // the slice's axis: the screen direction at this depth, orthogonal to the view vector
        const float3 px1 = rel_pos(uv + d2 * globals.inv_render_size, depth) - pos;
        const float3 x = normalize(px1 - v * dot(px1, v));
        const float3 ax = cross(x, v);
        // the normal projected into the slice
        const float3 np = n - ax * dot(n, ax);
        const float len = length(np);
        if (len < 1e-4f) { continue; }
        const float cos_g = clamp(dot(np / len, v), -1.0f, 1.0f);
        const float gamma = (dot(np, x) >= 0.0f ? 1.0f : -1.0f) * clamped_acos(cos_g);
        // each side's horizon as its cosine to v (-1: nothing above)
        float h_cos[2] = { -1.0f, -1.0f };
        for (uint side = 0; side < 2; ++side)
        {
            const float2 dir = side == 0u ? -d2 : d2;
            for (uint k = 0; k < TAU_GI_DO_STEPS; ++k)
            {
                const float t = (float(k) + frac(u.y + float(k) * 0.618034f)) / float(TAU_GI_DO_STEPS);
                const float2 sp = float2(px) + 0.5f + dir * max(t * t * r_px, 1.0f + float(k));
                if (any(sp < 0.0f) || any(sp >= float2(globals.render_size))) { break; }
                const float sd = depth_tex.Load(int3(int2(sp), 0)).r;
                if (sd <= 0.0f) { continue; }
                const float3 h = rel_pos(sp * globals.inv_render_size, sd) - pos;
                const float hl = length(h);
                const float c = dot(h, v) / max(hl, 1e-6f);
                const float w = saturate(2.0f - 2.0f * hl / TAU_GI_DO_RADIUS);
                h_cos[side] = max(h_cos[side], lerp(-1.0f, c, w));
            }
        }
        // the -x side as a negative angle from v, both within the hemisphere around the projected normal
        const float h0 = max(-clamped_acos(h_cos[0]), gamma - 0.5f * PI);
        const float h1 = min(clamped_acos(h_cos[1]), gamma + 0.5f * PI);
        const float sg = sin(gamma);
        const float a = 0.25f * (-cos(2.0f * h0 - gamma) + cos_g + 2.0f * h0 * sg) +
                        0.25f * (-cos(2.0f * h1 - gamma) + cos_g + 2.0f * h1 * sg);
        vis += len * a;
    }
    // not clamped to 1: one slice scatters around the visibility, clipping its high side would bias the average dark
    // (the filter clamps)
    raw[tid.xy] = max(vis / float(p.slices), 0.0f);
}

[shader("compute")]
[numthreads(TAU_GI_DO_GROUP, TAU_GI_DO_GROUP, 1)]
void cs_gi_occlusion_temporal(uint3 tid: SV_DispatchThreadID)
{
    const GiOcclusionParams p = getBufferAs<GiOcclusionParams>(pc.object_buffer)[0];
    const int2 size = int2(occlusion_size(p.scale));
    if (any(int2(tid.xy) >= size)) { return; }
    const int2 q = int2(tid.xy);
    RWTexture2D<uint> guide = getStorageImageUint(p.guide);
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    RWTexture2D<float4> hist_out = getStorageImage(p.hist_out);
    const uint g0 = guide[q];
    if (g0 == 0u)
    {
        hist_out[q] = float4(raw[q].r, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float gd = guide_depth(g0);
    const float3 ng = guide_normal(g0);
    // this frame's sample: the 3x3, the centre always counts
    float vsum = 0.0f;
    float wsum = 0.0f;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 t = clamp(q + int2(x, y), int2(0), size - 1);
            const float w = (x == 0 && y == 0) ? 1.0f : occlusion_weight(gd, ng, guide[t]);
            vsum += raw[t].r * w;
            wsum += w;
        }
    }
    float vis = vsum / wsum;
    // frames behind this one (0: a new surface)
    float n = 0.0f;
    if (p.hist_in != 0u)
    {
        const int2 px = full_res_pixel(q, p.scale);
        // full precision for the reprojection
        const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
        const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
        const float3 pos = globals.camera_pos.xyz + rel_pos(uv, depth);
        const float2 motion = getStorageImage(p.motion)[px].xy;
        const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
        const float expect = pclip.z / pclip.w;
        // texel q holds pixel q x scale (centre q x scale + 0.5): a still camera reads its own texel; last frame's
        // texels hold its jittered depth, the motion is jitter-free
        const float2 hp =
            ((uv + motion) * float2(globals.render_size) + (globals.prev_jitter - globals.jitter) - 0.5f) /
            float(p.scale);
        const int2 h0 = int2(floor(hp));
        const float2 fr = hp - float2(h0);
        RWTexture2D<uint> prev_guide = getStorageImageUint(p.prev_guide);
        RWTexture2D<float4> hist_in = getStorageImage(p.hist_in);
        float hv = 0.0f;
        float hn = 0.0f;
        float hw = 0.0f;
        for (uint i = 0; i < 4; ++i)
        {
            const int2 hq = h0 + int2(i & 1u, i >> 1u);
            if (any(hq < 0) || any(hq >= size)) { continue; }
            // the surface last frame's texel saw (0: sky, no match)
            const uint pg = prev_guide[hq];
            if (!gi_history_match(guide_depth(pg), guide_normal(pg), expect, TAU_GI_DO_DEPTH_REL, ng))
            {
                continue;
            }
            const float w = bilinear_weight(i, fr);
            const float2 h = hist_in[hq].xy;
            hv += h.x * w;
            hn += h.y * w;
            hw += w;
        }
        if (hw > 1e-3f)
        {
            n = min(hn / hw + 1.0f, p.n_max);
            vis = lerp(hv / hw, vis, 1.0f / (1.0f + n));
        }
    }
    hist_out[q] = float4(vis, n, 0.0f, 0.0f);
}

// axis 0: hist_out -> tmp, axis 1: tmp -> out
[shader("compute")]
[numthreads(TAU_GI_DO_GROUP, TAU_GI_DO_GROUP, 1)]
void cs_gi_occlusion_filter(uint3 tid: SV_DispatchThreadID)
{
    const GiOcclusionParams p = getBufferAs<GiOcclusionParams>(pc.object_buffer)[0];
    const int2 size = int2(occlusion_size(p.scale));
    if (any(int2(tid.xy) >= size)) { return; }
    const int2 q = int2(tid.xy);
    RWTexture2D<float4> src = getStorageImage(p.axis == 0u ? p.hist_out : p.tmp);
    RWTexture2D<uint> guide = getStorageImageUint(p.guide);
    // visibility, count
    const float2 c = src[q].xy;
    const uint g0 = guide[q];
    float vis = c.x;
    if (g0 != 0u)
    {
        const float gd = guide_depth(g0);
        const float3 ng = guide_normal(g0);
        const int r = clamp(int(float(TAU_GI_DO_FILTER_R) / (1.0f + c.y * TAU_GI_DO_FILTER_K) + 0.5f), 1,
                            TAU_GI_DO_FILTER_R);
        const float sigma = max(0.5f * float(r), 0.5f);
        const int2 step = p.axis == 0u ? int2(1, 0) : int2(0, 1);
        float vsum = 0.0f;
        float wsum = 0.0f;
        for (int k = -r; k <= r; ++k)
        {
            const int2 t = q + step * k;
            // off screen: left out, not copied from the edge
            if (any(t < 0) || any(t >= size)) { continue; }
            float w = exp(-0.5f * float(k * k) / (sigma * sigma));
            if (k != 0) { w *= occlusion_weight(gd, ng, guide[t]); }
            vsum += src[t].x * w;
            wsum += w;
        }
        vis = p.axis == 0u ? vsum / wsum : saturate(vsum / wsum);
    }
    if (p.axis == 0u)
    {
        getStorageImage(p.tmp)[q] = float4(vis, c.y, 0.0f, 0.0f);
        return;
    }
    getStorageImage(p.out)[q] = float4(vis, 0.0f, 0.0f, 0.0f);
}
