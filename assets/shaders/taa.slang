// TAA (render/post/taa.h): this frame's pixel reconstructed from its 3x3 jittered samples (Lanczos 2 around the pixel
// centre), last frame's output reprojected by the motion of the 3x3's closest surface (a cubic in 5 bilinear taps),
// clipped to the neighbourhood's colour box (mean +- GAMMA spreads in YCoCg, in motion inside its min / max) and
// blended: 1 / n over a pixel's first frames, at least ALPHA_STILL .. ALPHA_MOVING after. A pixel starts over off
// last frame's screen or where last frame's depth shows another surface. Colours weigh 1 / (1 + luma) throughout
// (a bright sample does not dominate its edge); the history keeps the linear HDR, the sample count in alpha
import tau_globals;
import tau_history;
import tau_noise;
import tau_view;

#include "tau/rhi/shader_shared.h"

static const uint TILE = 10;
// this frame's least weight once a pixel has history: still, and from a pixel of motion per frame on
static const float ALPHA_STILL = 0.05f;
static const float ALPHA_MOVING = 0.15f;
static const float N_MAX = 32.0f;
// its least weight where particles cover a pixel fully: they move on their own, the history there is another place's
static const float ALPHA_COVERED = 0.7f;
// the box's half size in spreads: still (the jitter alone brings detail in and out of the 3x3) and in motion, from
// 1 / STILL_ENDS pixels a frame on (the cubic below sharpens at every read: only the box stops that building up)
static const float STILL_ENDS = 16.0f;
static const float GAMMA_STILL = 2.0f;
static const float GAMMA_MOVING = 1.0f;
// last frame's depth (its 3x3) brackets the surface's within this share of its view distance
static const float DEPTH_TOL = 0.02f;
// a pixel's first frame takes exp(-WIDE d^2) (no history hides its aliasing yet), Lanczos 2 from its fourth on
static const float WIDE = 0.75f;
// the history's cubic: -0.5 is Catmull-Rom; a little more keeps the detail a moving image loses at every resampling
static const float CUBIC = -0.6f;

groupshared float3 gs_color[TILE * TILE];
groupshared float gs_depth[TILE * TILE];

float3 rgb_to_ycocg(float3 c)
{ return float3(0.25f * c.r + 0.5f * c.g + 0.25f * c.b, 0.5f * (c.r - c.b), 0.5f * c.g - 0.25f * (c.r + c.b)); }

float3 ycocg_to_rgb(float3 c) { return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

// c / (1 + luma) in YCoCg, and back
float3 weigh(float3 c) { return rgb_to_ycocg(c / (1.0f + luminance(c))); }

float3 unweigh(float3 w)
{
    const float3 c = max(ycocg_to_rgb(w), 0.0f);
    return c / max(1.0f - luminance(c), 1e-4f);
}

// a sample as the history may hold it: finite, not negative
float3 sane(float3 c) { return all(c == c) ? clamp(c, 0.0f, 65504.0f) : 0.0f; }

// Lanczos 2 of the squared distance (AMD's polynomial of it: no sine)
float lanczos2(float d2)
{
    d2 = min(d2, 4.0f);
    const float a = 0.4f * d2 - 1.0f;
    const float b = 0.25f * d2 - 1.0f;
    return (1.5625f * a * a - 0.5625f) * b * b;
}

// h moved toward the box's centre onto its surface when outside
float3 clip_to_box(float3 h, float3 lo, float3 hi)
{
    const float3 c = 0.5f * (lo + hi);
    const float3 e = 0.5f * (hi - lo) + 1e-7f;
    const float3 v = h - c;
    const float3 a = abs(v / e);
    const float m = max(a.x, max(a.y, a.z));
    return m > 1.0f ? c + v / m : h;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_taa(uint3 tid: SV_DispatchThreadID, uint3 gtid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    const TaaParams p = getBufferAs<TaaParams>(pc.object_buffer)[0];
    const int2 size = int2(globals.render_size);
    // the group's 8x8 with a pixel around it
    const int2 origin = int2(gid.xy) * 8 - 1;
    Texture2D color_tex = getTexture(p.color);
    Texture2D depth_tex = getTexture(p.depth);
    for (uint i = gtid.y * 8u + gtid.x; i < TILE * TILE; i += 64u)
    {
        const int2 q = clamp(origin + int2(int(i % TILE), int(i / TILE)), int2(0, 0), size - 1);
        gs_color[i] = weigh(sane(color_tex.Load(int3(q, 0)).rgb));
        gs_depth[i] = depth_tex.Load(int3(q, 0)).r;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(tid.xy >= globals.render_size)) { return; }

    const uint centre = (gtid.y + 1u) * TILE + gtid.x + 1u;
    // the closest surface of the 3x3 (reverse Z): its motion carries the edges of a moving object along
    float best_depth = gs_depth[centre];
    int2 best = int2(0, 0);
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            const float d = gs_depth[int(centre) + y * int(TILE) + x];
            if (d > best_depth)
            {
                best_depth = d;
                best = int2(x, y);
            }
        }
    }
    const int2 bp = clamp(int2(tid.xy) + best, int2(0, 0), size - 1);
    const float2 motion = getTexture(p.motion).Load(int3(bp, 0)).xy;
    const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
    const float2 prev_uv = uv + motion;

    float3 hist = 0.0f;
    float n_prev = 0.0f;
    if (p.history != TAU_BINDLESS_NONE && all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
    {
        // last frame's depth in the 3x3 around where the surface was (its jittered samples): it must bracket the
        // surface's there (a still one; a mover has no expected depth, the colour clip guards it)
        bool seen = true;
        Texture2D prev_depth = getTexture(p.prev_depth);
        SamplerState nearest = getSampler(SAMPLER_NEAREST_CLAMP);
        float pd_min = 1e30f;
        float pd_max = -1e30f;
        for (uint i = 0; i < 4u; i++)
        {
            // a whole texel back per footprint (no offset operand: that needs shaderImageGatherExtended)
            const float2 at = prev_uv - float2(float(i & 1u), float(i >> 1u)) * globals.inv_render_size;
            const float4 pd = prev_depth.GatherRed(nearest, at);
            pd_min = min(pd_min, min(min(pd.x, pd.y), min(pd.z, pd.w)));
            pd_max = max(pd_max, max(max(pd.x, pd.y), max(pd.z, pd.w)));
        }
        if (best_depth <= 0.0f) { seen = pd_min <= 0.0f; }
        else
        {
            const float2 buv = (float2(bp) + 0.5f) * globals.inv_render_size;
            const float3 pos = world_pos(buv, best_depth);
            const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
            const float2 cam = clip_motion(pclip, mul(globals.view_proj, float4(pos, 1.0f)));
            const bool mover = length((motion - cam) * float2(globals.render_size)) > 0.25f;
            const float expect = pclip.z / pclip.w;
            seen = mover || pclip.w <= 1e-4f ||
                   (expect >= pd_min * (1.0f - DEPTH_TOL) && expect <= pd_max * (1.0f + DEPTH_TOL));
        }
        if (seen)
        {
            float4 mid;
            const float4 h = sample_cubic(getTexture(p.history), prev_uv, float2(globals.render_size), CUBIC, mid);
            // in this frame's exposure
            hist = sane(h.rgb) * history_scale();
            n_prev = max(mid.a, 0.0f);
        }
    }
    const float n = min(n_prev + 1.0f, N_MAX);

    // this frame's pixel from its 3x3: sample q sits at q + 0.5 - jitter, so at o - jitter from the pixel's centre;
    // the neighbourhood's colour box
    const float settled = saturate((n - 1.0f) / 3.0f);
    float3 cur = 0.0f;
    float wsum = 0.0f;
    float3 m1 = 0.0f;
    float3 m2 = 0.0f;
    float3 mn = 1e30f;
    float3 mx = -1e30f;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            const float3 c = gs_color[int(centre) + y * int(TILE) + x];
            const float2 d = float2(float(x), float(y)) - globals.jitter;
            const float w = lerp(exp(-WIDE * dot(d, d)), lanczos2(d.x * d.x) * lanczos2(d.y * d.y), settled);
            cur += c * w;
            wsum += w;
            m1 += c;
            m2 += c * c;
            mn = min(mn, c);
            mx = max(mx, c);
        }
    }
    // the negative lobes overshoot
    cur = clamp(cur / wsum, mn, mx);

    float3 result = cur;
    if (n_prev > 0.0f)
    {
        float3 h = weigh(hist);
        const float3 mean = m1 / 9.0f;
        const float3 sd = sqrt(max(m2 / 9.0f - mean * mean, 0.0f));
        const float speed = length(motion * float2(globals.render_size));
        const float moving = saturate(speed);
        const float narrow = saturate(speed * STILL_ENDS);
        const float gamma = lerp(GAMMA_STILL, GAMMA_MOVING, narrow);
        const float3 lo = mean - gamma * sd;
        const float3 hi = mean + gamma * sd;
        h = clip_to_box(h, lerp(lo, max(mn, lo), narrow), lerp(hi, min(mx, hi), narrow));
        float alpha = max(1.0f / n, lerp(ALPHA_STILL, ALPHA_MOVING, moving));
        if (p.covered != 0u)
        {
            const float covered = 1.0f - saturate(color_tex.Load(int3(int2(tid.xy), 0)).a);
            alpha = max(alpha, ALPHA_COVERED * covered);
        }
        result = lerp(h, cur, alpha);
    }
    const float2 u = screen_noise(tid.xy, NOISE_TAA);
    // rounded stochastically: a small weight's step survives the half floats
    getStorageImage(p.out)[tid.xy] = float4(round_half_stochastic(unweigh(result), float3(u, frac(u.x + u.y))), n);
}
