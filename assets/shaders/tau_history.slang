// last frame's images: where a point was, a history texel's acceptance and the 2x2 bilinear fetch over them, a ray
// hit's radiance from last frame's lit image, the history check views' colours
module tau_history;

import tau_gbuffer;
import tau_globals;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

// the jitter-free uv offset to last frame (the G-buffer's motion) of a point at these clip positions, last frame's
// (prev_view_proj) and this frame's
public float2 clip_motion(float4 prev_clip, float4 clip)
{
    return (prev_clip.xy / prev_clip.w - clip.xy / clip.w) * 0.5f -
           (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
}

// where a history finds a point at prev_clip last frame (prev_view_proj): as uv + motion of the pixel showing it now
public float2 history_uv(float4 prev_clip)
{
    return prev_clip.xy / prev_clip.w * 0.5f + 0.5f - (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
}

// where a history read finds the surface of the pixel at uv, in last frame's pixels (centres on integers): a history
// texel holds what its pixel showed, so a still camera reads its own texel; resampling at the jitter's offset would
// blur a history a little every frame (and bias it at edges)
public float2 history_pixel(float2 uv, float2 motion) { return (uv + motion) * float2(globals.render_size) - 0.5f; }

// last frame's texel (device depth pd, normal pn) shows the surface expected at device depth expect: within tol
// (relative: reverse depth is ~1 / distance), facing within min_cos of n
public bool history_accept(float pd, float3 pn, float expect, float tol, float3 n, float min_cos)
{ return pd > 0.0f && abs(pd - expect) <= tol * expect && dot(pn, n) >= min_cos; }

// a bilinear tap's weight, i in 0..3 over (0,0) (1,0) (0,1) (1,1)
public float bilinear_weight(uint i, float2 fr)
{ return ((i & 1u) != 0u ? fr.x : 1.0f - fr.x) * ((i >> 1u) != 0u ? fr.y : 1.0f - fr.y); }

// a texture at uv through a cubic (sharp -0.5: Catmull-Rom, lower: sharper) in 5 bilinear taps: the 4x4's corners
// dropped, the weights renormalised. centre: the middle tap alone, a bilinear mean of the 2x2 around uv
public float4 sample_cubic(Texture2D tex, float2 uv, float2 size, float sharp, out float4 centre)
{
    SamplerState s = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 pos = uv * size;
    const float2 p1 = floor(pos - 0.5f) + 0.5f;
    const float2 f = pos - p1;
    const float2 w0 = sharp * f * (1.0f - f) * (1.0f - f);
    const float2 w1 = 1.0f + f * f * ((sharp + 2.0f) * f - (sharp + 3.0f));
    const float2 w2 = f * (f * ((2.0f * sharp + 3.0f) - (sharp + 2.0f) * f) - sharp);
    const float2 w3 = sharp * f * f * (1.0f - f);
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

// a pass's test of last frame's texel q against its surface
public interface IHistoryGuide
{
    bool accept(int2 q);
}

// a pass's history read: texel q at bilinear weight w
public interface IHistoryRead
{
    [mutating]
    void add(int2 q, float w);
}

// last frame's depth (sampled) and G-buffer normal: the geometric (zw) or, SHADING, the shading normal (xy)
public struct GBufferGuide<let SHADING : bool> : IHistoryGuide
{
    public Texture2D depth;
    public RWTexture2D<float4> normal;
    public float expect;
    public float tol;
    public float3 n;
    public float min_cos;

    public bool accept(int2 q)
    {
        const float pd = depth.Load(int3(q, 0)).r;
        return history_accept(pd, oct_decode(SHADING ? normal[q].xy : normal[q].zw), expect, tol, n, min_cos);
    }
}

// a history guide that also wants last frame's texel in the pixel's region (regions.h): prev the region's id last frame
// (region_prev_id); texel q held full-res pixel q x scale + pick (scale 1, pick 0: full res)
public struct RegionGuide<G : IHistoryGuide> : IHistoryGuide
{
    public G inner;
    public uint prev;
    public uint scale;
    public uint2 pick;

    public bool accept(int2 q)
    {
        return prev_pixel_region(min(uint2(q) * scale + pick, globals.render_size - 1u)) == prev && inner.accept(q);
    }
}

// inner for a pixel of region (0: the view's own), its texels at 1 / scale picked at pick
public RegionGuide<G> region_guide<G : IHistoryGuide>(G inner, uint region, uint scale, uint2 pick)
{
    RegionGuide<G> r;
    r.inner = inner;
    r.prev = region_prev_id(region);
    r.scale = scale;
    r.pick = pick;
    return r;
}

// pp on the nearest texel where only rounding keeps it off: a still camera reads one texel, not four
public float2 history_snap(float2 pp)
{
    const float2 q = round(pp);
    return float2(abs(pp.x - q.x) < 1.0f / 256.0f ? q.x : pp.x, abs(pp.y - q.y) < 1.0f / 256.0f ? q.y : pp.y);
}

// the 2x2 bilinear footprint at at (last frame's texels, centres on integers) inside [0, size): each texel the guide
// accepts, read at its bilinear weight
public void history_fetch<G : IHistoryGuide, R : IHistoryRead>(G guide, inout R read, float2 at, int2 size)
{
    const float2 pp = history_snap(at);
    const int2 p0 = int2(floor(pp));
    const float2 fr = pp - float2(p0);
    for (uint i = 0; i < 4; ++i)
    {
        const int2 q = p0 + int2(i & 1u, i >> 1u);
        const float w = bilinear_weight(i, fr);
        if (w <= 0.0f || any(q < 0) || any(q >= size)) { continue; }
        if (!guide.accept(q)) { continue; }
        read.add(q, w);
    }
}

// at's nearest texel and the 8 around it, for a surface the footprint does not show (an edge pixel shows either side of
// it as the jitter moves): the nearer the more. guide: best one that knows the surface's depth at each texel
// (PlaneGuide)
public void history_near<G : IHistoryGuide, R : IHistoryRead>(G guide, inout R read, float2 at, int2 size)
{
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 q = int2(round(at)) + int2(x, y);
            if (any(q < 0) || any(q >= size) || !guide.accept(q)) { continue; }
            read.add(q, exp2(-float(x * x + y * y)));
        }
    }
}

// last frame's depth and geometric normal against a tangent plane, device depth dot(plane, (texel, 1)) (history_plane),
// the normals within 60 deg: for bent surfaces
public struct PlaneGuide : IHistoryGuide
{
    public Texture2D depth;
    public RWTexture2D<float4> normal;
    public float3 plane;
    public float tol;
    public float3 n;

    public bool accept(int2 q)
    {
        const float pd = depth.Load(int3(q, 0)).r;
        return history_accept(pd, oct_decode(normal[q].zw), dot(plane, float3(float2(q), 1.0f)), tol, n, 0.5f);
    }
}

// a pass's accepted weight alone: the history check views
public struct HistoryWeight : IHistoryRead
{
    public float hw;

    [mutating]
    public void add(int2 q, float w) { hw += w; }
}

// a history check view's colour at accepted weight hw: green every tap, yellow some (an edge: the pass reads the
// accepted ones), red none (disoccluded, off screen); has_history false: magenta (a cut, the first frame)
public float3 history_check_color(bool has_history, float hw)
{
    if (!has_history) { return float3(1.0f, 0.0f, 1.0f); }
    if (hw > 0.999f) { return float3(0.1f, 0.85f, 0.2f); }
    return hw > 1e-3f ? float3(1.0f, 0.8f, 0.1f) : float3(1.0f, 0.1f, 0.05f);
}

// last frame's lit image (pre-exposed at its exposure) at prev_uv, in this frame's exposure; false: off last frame's
// screen or not a number
public bool prev_color_at(uint prev_color, float2 prev_uv, out float3 radiance)
{
    radiance = 0.0f;
    if (any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return false; }
    const float4 c = getTexture(prev_color).Load(int3(int2(prev_uv * float2(globals.render_size)), 0));
    radiance = c.rgb * history_scale();
    return all(c == c);
}

// a ray's hit at hit_pos (geometric normal hit_ng, facing the ray) from last frame's lit image, where the hit is the
// visible surface at its pixel: depth within 2 % (reverse depth is ~1 / distance), within ~3 pixels of it (a mirror
// shows it directly: not the floor just in front of a hidden contact), the facing geometric normals agree. Through the
// pixel's motion. albedo (the G-buffer's; 0: shown) skips a light-backed decal's glow; footprint measures the 3 pixels
// on the hit's surface, longer where the camera sees it at a grazing angle (a diffuse bounce takes any point of the
// pixel's strip there; a mirror needs the point itself), refused past TAU_GI_GATHER_SCREEN_FOOTPRINT m (from afar its
// pixel stands for metres of the surface). REGIONS: hit_pos in the view's frame, its pixel in region (the ray's)
public bool screen_reuse<let REGIONS : bool>(uint depth, uint normal, uint motion, uint prev_color, uint albedo,
                                            bool footprint, float3 hit_pos, float3 hit_ng, uint region,
                                            out float3 radiance)
{
    radiance = 0.0f;
    const float4 clip = mul(globals.view_proj, float4(hit_pos, 1.0f));
    if (clip.w <= 1e-4f) { return false; }
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5f + 0.5f;
    if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return false; }
    const int2 px = int2(uv * float2(globals.render_size));
    if (REGIONS && pixel_region(uint2(px)) != region) { return false; }
    const float d = getTexture(depth).Load(int3(px, 0)).r;
    if (d <= 0.0f || abs(d - ndc.z) > 0.02f * ndc.z) { return false; }
    const float3 vis_pos = world_pos((float2(px) + 0.5f) * globals.inv_render_size, d);
    const float facing = footprint ? max(abs(dot(hit_ng, normalize(hit_pos - globals.camera_pos.xyz))), 0.1f) : 1.0f;
    if (footprint && globals.pixel_spread * clip.w / facing > TAU_GI_GATHER_SCREEN_FOOTPRINT) { return false; }
    if (length(vis_pos - hit_pos) > 3.0f * globals.pixel_spread * clip.w / facing + 0.01f) { return false; }
    if (dot(oct_decode(getStorageImage(normal)[px].zw), hit_ng) < 0.9f) { return false; }
    if (albedo != TAU_BINDLESS_NONE && albedo_glow(getTexture(albedo).Load(int3(px, 0)).a)) { return false; }
    return prev_color_at(prev_color, uv + getStorageImage(motion)[px].xy, radiance);
}
