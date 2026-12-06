// TAA (render/post/taa.h): this frame's pixel reconstructed from its 3x3 jittered samples (a Blackman-Harris fit
// around the pixel centre), last frame's output reprojected by the motion of the 3x3's closest surface (Catmull-Rom
// in 5 bilinear taps), clipped to the neighbourhood's colour box (mean +- GAMMA spreads in YCoCg, inside its min / max)
// and blended: 1 / n over a pixel's first frames, at least ALPHA_STILL .. ALPHA_MOVING after. A pixel starts over off
// last frame's screen or where last frame's depth shows another surface. Colours weigh 1 / (1 + luma) throughout
// (a bright sample does not dominate its edge); the history keeps the linear HDR, the sample count in alpha
import tau_globals;
import tau_noise;

#include "tau/rhi/shader_shared.h"

static const uint TILE = 10;
// this frame's least weight once a pixel has history: still, and from a pixel of motion per frame on
static const float ALPHA_STILL = 0.05f;
static const float ALPHA_MOVING = 0.1f;
static const float N_MAX = 32.0f;
// the accumulate switch's frames: then its mean is held (a longer half-float mean drifts with its rounding)
static const float N_ACCUMULATE = 64.0f;
static const float GAMMA = 1.0f;
// last frame's depth (its 3x3) brackets the surface's within this share of its view distance
static const float DEPTH_TOL = 0.02f;
// the Blackman-Harris fit exp(-k d^2): k for a pixel's first frame (wider: no history hides its aliasing yet), and
// from its fourth on
static const float SHARP_NEW = 0.75f;
static const float SHARP = 2.29f;
static const uint NOISE_TAA = 11;

groupshared float3 gs_color[TILE * TILE];
groupshared float gs_depth[TILE * TILE];

float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

float3 rgb_to_ycocg(float3 c)
{ return float3(0.25f * c.r + 0.5f * c.g + 0.25f * c.b, 0.5f * (c.r - c.b), 0.5f * c.g - 0.25f * (c.r + c.b)); }

float3 ycocg_to_rgb(float3 c) { return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

// c / (1 + luma) in YCoCg, and back
float3 weigh(float3 c) { return rgb_to_ycocg(c / (1.0f + luma(c))); }

float3 unweigh(float3 w)
{
    const float3 c = max(ycocg_to_rgb(w), 0.0f);
    return c / max(1.0f - luma(c), 1e-4f);
}

// a sample as the history may hold it: finite, not negative
float3 sane(float3 c) { return all(c == c) ? clamp(c, 0.0f, 65504.0f) : 0.0f; }

// Catmull-Rom of a bilinear texture at uv in 5 taps (the 4x4's corners dropped, the weights renormalised); centre:
// the middle tap alone (a bilinear mean of the 2x2 around uv)
float4 catmull_rom(Texture2D tex, float2 uv, float2 size, out float4 centre)
{
    SamplerState s = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 pos = uv * size;
    const float2 p1 = floor(pos - 0.5f) + 0.5f;
    const float2 f = pos - p1;
    const float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    const float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    const float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    const float2 w3 = f * f * (-0.5f + 0.5f * f);
    const float2 w12 = w1 + w2;
    const float2 t0 = (p1 - 1.0f) / size;
    const float2 t12 = (p1 + w2 / w12) / size;
    const float2 t3 = (p1 + 2.0f) / size;
    centre = tex.SampleLevel(s, t12, 0.0f);
    const float wc = w12.x * w12.y;
    const float wt = w12.x * w0.y;
    const float wl = w0.x * w12.y;
    const float wr = w3.x * w12.y;
    const float wb = w12.x * w3.y;
    const float4 sum = centre * wc + tex.SampleLevel(s, float2(t12.x, t0.y), 0.0f) * wt +
                       tex.SampleLevel(s, float2(t0.x, t12.y), 0.0f) * wl +
                       tex.SampleLevel(s, float2(t3.x, t12.y), 0.0f) * wr +
                       tex.SampleLevel(s, float2(t12.x, t3.y), 0.0f) * wb;
    return sum / (wc + wt + wl + wr + wb);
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

// the half float the value rounds to, the rounding direction random (unbiased): a small weight's change would
// otherwise round away (an EMA of 0.05 stalls up to ~1 % short of its target in half floats)
float3 dither_half(float3 c, float3 u)
{
    const float3 ulp = exp2(floor(log2(max(c, 6.104e-5f))) - 10.0f);
    return max(c + (u - 0.5f) * ulp, 0.0f);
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
    if (p.history != TAU_NULL_HANDLE && all(prev_uv > 0.0f) && all(prev_uv < 1.0f))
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
            const float4 w = mul(globals.inv_view_proj_rel, float4(buv * 2.0f - 1.0f, best_depth, 1.0f));
            const float3 pos = globals.camera_pos.xyz + w.xyz / w.w;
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
            const float4 h = catmull_rom(getTexture(p.history), prev_uv, float2(globals.render_size), mid);
            // in this frame's exposure
            hist = sane(h.rgb) * (globals.exposure / max(globals.prev_exposure, 1e-30f));
            n_prev = max(mid.a, 0.0f);
        }
    }
    // held: its own texel (a still view's motion under the jitter is ~1e-7, not 0: resampled, it would creep)
    if (p.accumulate != 0u && n_prev >= N_ACCUMULATE)
    {
        const float4 own = getTexture(p.history).Load(int3(tid.xy, 0));
        getStorageImage(p.out)[tid.xy] = float4(own.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f)), own.a);
        return;
    }
    const float n = p.accumulate != 0u ? n_prev + 1.0f : min(n_prev + 1.0f, N_MAX);

    // this frame's pixel from its 3x3: sample q sits at q + 0.5 - jitter, so at o - jitter from the pixel's centre;
    // the neighbourhood's colour box
    const float k = lerp(SHARP_NEW, SHARP, saturate((n - 1.0f) / 3.0f));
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
            const float w = exp(-k * dot(d, d));
            cur += c * w;
            wsum += w;
            m1 += c;
            m2 += c * c;
            mn = min(mn, c);
            mx = max(mx, c);
        }
    }
    cur /= wsum;

    float3 result = cur;
    if (n_prev > 0.0f)
    {
        float3 h = weigh(hist);
        if (p.accumulate == 0u)
        {
            const float3 mean = m1 / 9.0f;
            const float3 sd = sqrt(max(m2 / 9.0f - mean * mean, 0.0f));
            h = clip_to_box(h, max(mn, mean - GAMMA * sd), min(mx, mean + GAMMA * sd));
        }
        const float speed = length(motion * float2(globals.render_size));
        const float alpha =
            p.accumulate != 0u ? 1.0f / n : max(1.0f / n, lerp(ALPHA_STILL, ALPHA_MOVING, saturate(speed)));
        result = lerp(h, cur, alpha);
    }
    const float2 u = screen_noise(tid.xy, NOISE_TAA);
    getStorageImage(p.out)[tid.xy] = float4(dither_half(unweigh(result), float3(u, frac(u.x + u.y))), n);
}
