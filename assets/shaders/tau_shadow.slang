// directional light visibility from the cascades (dir_light_shadows.slang renders them), false outside every cascade
// (the caller traces). Each reaches twice as far as the one before, and what they answer must not show which one was
// read: depths compare against the receiver's plane (no offset aside that grows with a texel, it moves the shadow's
// edge), and a filter's width follows the penumbra or the distance, not the texel
//   dir_light_shadow_pcf: 5x5 texels in 9 bilinear compare taps, two cascades where one runs over into the next
//   dir_light_shadow_pcss: the casters around by the half width of the penumbra each one throws (its distance x tan(the
//     directional light's angular radius)): two groups filtered at their mean widths, each in the cascade whose texels
//     fit its width, the finest left to a ray; sunflower taps rotated per pixel, each a bilinear 2x2 gather; the
//     atlas's min / max pyramid decides fully lit and fully shadowed lookups without taps (exact)
// local lights' visibility from their atlas faces (light_shadows.slang renders them):
//   local_shadow_map: PCSS with the light's radius (4 blocker gathers, 8 filter gathers), the atlas's min / max
//     deciding fully lit and fully shadowed lookups without taps (exact)
module tau_shadow;

import tau_globals;
import tau_history;
import tau_lights;
import tau_noise;
import tau_regions;

#include "tau/rhi/shader_shared.h"

// the cascades a lookup reads: the view's (dir_light_maps: the globals, read where used) or a view region's own
// (region_dir_light_maps)
public struct DirLightMaps
{
    public uint region;         // 0: the view's
    public uint64_t region_cascades; // DirLightCascades, 0: none
    public uint region_atlas;   // sampled id
    public uint minmax;         // sampled id (PCSS's early-out); TAU_BINDLESS_NONE: the caller's

    public uint64_t cascades() { return region != 0u ? region_cascades : globals.dir_light_cascades; }
    public uint atlas() { return region != 0u ? region_atlas : globals.dir_light_atlas; }
};

public DirLightMaps dir_light_maps()
{
    DirLightMaps m;
    m.region = 0u;
    m.region_cascades = 0u;
    m.region_atlas = TAU_BINDLESS_NONE;
    m.minmax = TAU_BINDLESS_NONE;
    return m;
}

// a view region pixel's maps (region 0: the view's own pixel): with TAU_DIR_LIGHT_REGION_MAPS its region's own
// cascades (none: every lookup misses, a ray), else the view's
public DirLightMaps region_dir_light_maps(uint region)
{
    DirLightMaps m = dir_light_maps();
    if (region == 0u || (globals.dir_light_flags & TAU_DIR_LIGHT_REGION_MAPS) == 0u) { return m; }
    const RegionDirLight r = getBufferAs<RegionDirLight>(globals.region_dir_lights)[region - 1u];
    m.region = region;
    m.region_cascades = r.cascades;
    m.region_atlas = r.atlas;
    m.minmax = r.minmax;
    return m;
}

public static const float2 POISSON16[16] = {
    float2(-0.94201624f, -0.39906216f), float2(0.94558609f, -0.76890725f), float2(-0.09418410f, -0.92938870f),
    float2(0.34495938f, 0.29387760f),   float2(-0.91588581f, 0.45771432f), float2(-0.81544232f, -0.87912464f),
    float2(-0.38277543f, 0.27676845f),  float2(0.97484398f, 0.75648379f),  float2(0.44323325f, -0.97511554f),
    float2(0.53742981f, -0.47373420f),  float2(-0.26496911f, -0.41893023f), float2(0.79197514f, 0.19090188f),
    float2(-0.24188840f, 0.99706507f),  float2(-0.81409955f, 0.91437590f), float2(0.19984126f, 0.78641367f),
    float2(0.14383161f, -0.14100790f)
};

// 8 points spread evenly over the unit disc (a sunflower's), growing outwards
static const float2 DISC8[8] = {
    float2(0.25000000f, 0.00000000f), float2(-0.31929009f, 0.29249588f),
    float2(0.04887247f, -0.55687654f), float2(0.40244448f, 0.52491756f),
    float2(-0.73853511f, -0.13063646f), float2(0.69960493f, -0.44503139f),
    float2(-0.23400416f, 0.87048380f), float2(-0.44627131f, -0.85926825f)
};

// the cascade of pos by its distance from the eye, -1: past them all. Its map reaches past it by every filter's reach.
// share: the distance as a share of its reach
public int dir_light_cascade_at(DirLightMaps m, float3 pos, out float share)
{
    share = 1.0f;
    if (m.cascades() == 0u) { return -1; }
    DirLightCascades* cascades = (DirLightCascades*)m.cascades();
    const float4 eye = cascades.eye;
    const float3 d = pos - eye.xyz;
    // reaches the first one's x 2^c
    const float f = 0.5f * log2(max(dot(d, d) * eye.w, 1e-8f));
    const uint c = max(uint(max(ceil(f), 0.0f)), cascades.first);
    if (c > cascades.last) { return -1; }
    share = exp2(f - float(c));
    return int(c);
}

// the share of a cascade's reach from which the PCF fades into the next one
static const float PCF_FADE = 0.9f;

// a surface point in a cascade's map
public struct CascadePoint
{
    public float2 tc;    // atlas texels
    public float z;      // depth along the light (m), the bias taken off
    public float2 slope; // the surface's depth per texel aside (m)
    public float texel;  // m
    public float range;  // the map's depth range (m)
};

// a cascade's matrix and info, read once
public struct CascadeRow
{
    public float4x4 view_proj;
    public float4 info;

    // the receiver's plane across the light: metres deeper per metre aside, the same in every cascade. Past ~87
    // degrees from the light held (hardly any reaches it)
    public float2 slope(float3 ng)
    {
        const float half_size = 0.5f * float(globals.dir_light_shadow_res) * info.x;
        const float3 n = float3(dot(view_proj[0].xyz, ng) * half_size, dot(view_proj[1].xyz, ng) * half_size,
                                dot(view_proj[2].xyz, ng) * info.y);
        return n.xy / max(-n.z, 0.05f);
    }

    public CascadePoint point(float3 pos, float2 slope)
    {
        const float3 q = mul(view_proj, float4(pos, 1.0f)).xyz;
        CascadePoint p;
        p.tc = (q.xy * 0.5f + 0.5f) * float(globals.dir_light_shadow_res) + info.zw;
        p.texel = info.x;
        p.range = info.y;
        // half a texel off the surface, deeper the flatter the light: a fold inside a texel is no blocker. And a 16-bit
        // step of the map
        const float off = 0.5f * sqrt(1.0f + dot(slope, slope));
        p.z = min(q.z, 1.0f) * info.y - off * info.x - info.y * (1.0f / 65535.0f);
        p.slope = slope * info.x;
        return p;
    }
};

public CascadeRow cascade_row(DirLightCascades* cascades, uint c)
{
    CascadeRow r;
    r.view_proj = cascades.cascades[c].view_proj;
    r.info = cascades.cascades[c].info;
    return r;
}

public CascadePoint cascade_point(DirLightCascades* cascades, uint c, float3 pos, float2 slope)
{ return cascade_row(cascades, c).point(pos, slope); }

// how far (m) the four texels around the point o (texels) aside lie in front of the receiver's plane, <= 0: behind it;
// w: their bilinear weights. Past the depth range the map holds its clear: nothing drawn there, lit
float4 cascade_blockers(Texture2D atlas, SamplerState smp, float2 inv_atlas, CascadePoint p, float2 o, out float4 w)
{
    const float2 t = p.tc + o - 0.5f;
    const float2 b = floor(t);
    const float2 f = t - b;
    // x (0,1), y (1,1), z (1,0), w (0,0)
    w = float4((1.0f - f.x) * f.y, f.x * f.y, f.x * (1.0f - f.y), (1.0f - f.x) * (1.0f - f.y));
    const float4 d = atlas.GatherRed(smp, (b + 1.0f) * inv_atlas) * p.range;
    const float z = p.z + dot(p.slope, b + 0.5f - p.tc);
    return min(z + float4(p.slope.y, p.slope.x + p.slope.y, p.slope.x, 0.0f), p.range) - d;
}

// how far the nearest of those lies in front, <= 0: none
float cascade_nearest(Texture2D atlas, SamplerState smp, float2 inv_atlas, CascadePoint p, float2 o)
{
    float4 w;
    const float4 b = cascade_blockers(atlas, smp, inv_atlas, p, o, w);
    return max(max(b.x, b.y), max(b.z, b.w));
}

// optimized PCF (Castano 2013): 5x5 texels in 9 bilinear taps; fixed taps (nothing here leans on a temporal AA). The
// sampler tests a tap's four texels against one depth, the plane's at the tap: half a texel of its slope more
float cascade_pcf(Texture2D atlas, float2 inv_atlas, CascadePoint p)
{
    SamplerComparisonState smp = getDepthCompareSampler();
    const float2 cb = floor(p.tc + 0.5f);
    const float2 s = p.tc + 0.5f - cb;
    const float2 corner = cb - 0.5f - p.tc;
    const float2 w0 = 4.0f - 3.0f * s;
    const float2 w2 = 1.0f + 3.0f * s;
    const float2 ws[3] = { w0, float2(7.0f), w2 };
    const float2 os[3] = { corner + (3.0f - 2.0f * s) / w0 - 2.0f, corner + (3.0f + s) / 7.0f, corner + s / w2 + 2.0f };
    const float2 slope = p.slope / p.range;
    const float z = p.z / p.range - 0.5f * (abs(slope.x) + abs(slope.y));
    float sum = 0.0f;
    for (uint j = 0; j < 3u; j++)
    {
        for (uint i = 0; i < 3u; i++)
        {
            const float2 o = float2(os[i].x, os[j].y);
            sum += ws[i].x * ws[j].y * atlas.SampleCmpLevelZero(smp, (p.tc + o) * inv_atlas, z + dot(slope, o));
        }
    }
    return sum / 144.0f;
}

// its width follows the texel: over the last part of a cascade's reach it runs over into the next one's
public bool dir_light_shadow_pcf(DirLightMaps m, float3 pos, float3 ng, out float vis)
{
    vis = 1.0f;
    float share;
    const int c = dir_light_cascade_at(m, pos, share);
    if (c < 0) { return false; }
    DirLightCascades* cascades = (DirLightCascades*)m.cascades();
    const float next = uint(c) < cascades.last ? saturate((share - PCF_FADE) / (1.0f - PCF_FADE)) : 0.0f;
    const float2 inv_atlas = cascades.inv_atlas;
    Texture2D atlas = getTexture(m.atlas());
    const CascadeRow row = cascade_row(cascades, uint(c));
    const float2 slope = row.slope(ng);
    vis = cascade_pcf(atlas, inv_atlas, row.point(pos, slope));
    if (next > 0.0f)
    {
        vis = lerp(vis, cascade_pcf(atlas, inv_atlas, cascade_point(cascades, uint(c) + 1u, pos, slope)), next);
    }
    return true;
}

// one 2x2 gather at the centre, where the samples average over many rays, cells and frames: the GI's secondary shading
// (a texel along the normal) and the medium (ng 0). bias: texels; false outside every cascade, vis 1
public bool dir_light_shadow_coarse(DirLightMaps m, float3 pos, float3 ng, float bias, out float vis)
{
    vis = 1.0f;
    float share;
    const int c = dir_light_cascade_at(m, pos, share);
    if (c < 0) { return false; }
    DirLightCascades* cascades = (DirLightCascades*)m.cascades();
    const CascadeRow row = cascade_row(cascades, uint(c));
    const float4 info = row.info;
    const float3 q = mul(row.view_proj, float4(pos + ng * info.x, 1.0f)).xyz;
    const float2 tc = (q.xy * 0.5f + 0.5f) * float(globals.dir_light_shadow_res) + info.zw;
    const float4 d = getTexture(m.atlas()).GatherRed(getSampler(SAMPLER_LINEAR_CLAMP), tc * cascades.inv_atlas);
    vis = dot(float4(d >= q.z - bias * info.x / info.y), 0.25f);
    return true;
}

// the depth range of every atlas texel within reach texels of tc (atlas texels): the 1 or 2 cells an axis it touches in
// the finest pyramid level (cell << level texels each) whose cell spans the reach's diameter; false: wider than the
// coarsest cell
bool shadow_minmax(uint minmax, uint cell, uint levels, float2 tc, float reach, out float lo, out float hi)
{
    lo = 0.0f;
    hi = 1.0f;
    uint level = 0;
    while (float(cell << level) < 2.0f * reach)
    {
        if (++level == levels) { return false; }
    }
    Texture2D mm = getTexture(minmax);
    uint2 size;
    uint mips;
    mm.GetDimensions(level, size.x, size.y, mips);
    const int2 last = int2(size) - 1;
    const int2 c0 = clamp(int2(floor((tc - reach) / float(cell << level))), 0, last);
    const int2 c1 = clamp(int2(floor((tc + reach) / float(cell << level))), 0, last);
    const float2 m00 = mm.Load(int3(c0, int(level))).rg;
    const float2 m10 = mm.Load(int3(c1.x, c0.y, int(level))).rg;
    const float2 m01 = mm.Load(int3(c0.x, c1.y, int(level))).rg;
    const float2 m11 = mm.Load(int3(c1, int(level))).rg;
    lo = min(min(m00.x, m10.x), min(m01.x, m11.x));
    hi = max(max(m00.y, m10.y), max(m01.y, m11.y));
    return true;
}

// a caster whose penumbra has a half width of fewer texels of its distance's cascade is a ray's
static const float RAY_TEXELS = 3.0f;
// a wider penumbra is filtered in the cascade where its half width is at most this many texels: the taps stay as close
// together, the noise as low at every width
static const float FILTER_TEXELS = 8.0f;

// past every caster (m), a 16-bit float
static const float DIR_LIGHT_RAY_LENGTH = 6e4f;

float count(bool4 b) { return dot(float4(b), 1.0f); }

// the widest penumbra of the casters in front (w > 0) that are a ray's
float near_widest(float4 w, float fine)
{
    const float4 n = w * float4(w <= fine);
    return max(max(n.x, n.y), max(n.z, n.w));
}

// how many cascades further out a filter of half width w (m) reads
uint coarser_by(float w, float texel) { return uint(max(ceil(log2(max(w / (FILTER_TEXELS * texel), 1.0f))), 0.0f)); }

// the disc that gives a penumbra of a half width of r texels: the bilinear taps and the map's own texels widen it
float filter_disc(float r) { return min(sqrt(max(r * r - 1.0f, 0.25f)), TAU_DIR_LIGHT_SHADOW_MAX_RADIUS); }

// the depths (m) around p within reach texels: every texel in front of nothing: lit, every one a blocker: dark (each
// tap's plane depth included); widest: the highest caster's penumbra (half its width, m). True: that caster lies on the
// map's near plane, maybe above it
bool cascade_bounds(uint minmax, CascadePoint p, float reach, float tan_radius, out bool lit, out bool dark,
                    out float widest)
{
    float lo, hi;
    shadow_minmax(minmax, TAU_DIR_LIGHT_MINMAX_CELL, TAU_DIR_LIGHT_MINMAX_LEVELS, p.tc, reach, lo, hi);
    const float g = (abs(p.slope.x) + abs(p.slope.y)) * reach;
    lit = lo * p.range >= p.z + g;
    dark = hi * p.range < p.z - g;
    widest = max(p.z - lo * p.range, 0.0f) * tan_radius;
    return lo <= 0.0f;
}

// penumbrae from the casters' distance. One mean distance for all of them is wrong where a near caster meets a far one
// (its sharp edge gets the far one's width, light runs around the corner), so they are told apart by the width of their
// own penumbra (all widths here: half of it, m): up to RAY_TEXELS a ray's, the others filtered, in two groups where
// their widths differ. The taps rotate per pixel (px) and frame, the filter pass's history averages them; minmax: the
// pyramid's sampled id. ray: the length (m) of the rays vis still lacks, 0: none; ray_width: the widest penumbra they
// are for, 0: unknown; true: fully lit or fully shadowed, exact
public bool dir_light_shadow_pcss(DirLightMaps m, float3 pos, float3 ng, uint2 px, uint minmax, out float vis,
                                  out float ray, out float ray_width)
{
    vis = 1.0f;
    ray = 0.0f;
    ray_width = 0.0f;
    float share;
    const int ci = dir_light_cascade_at(m, pos, share);
    if (ci < 0)
    {
        ray = DIR_LIGHT_RAY_LENGTH;
        return false;
    }
    const uint c = uint(ci);
    DirLightCascades* cascades = (DirLightCascades*)m.cascades();
    // not 0 for a light without a size: a width of 0 means no caster
    const float tan_radius = max(globals.dir_light_tan, 1e-5f);
    const CascadeRow row = cascade_row(cascades, c);
    const float2 slope = row.slope(ng);
    const CascadePoint own = row.point(pos, slope);

    // every caster around is in the pixel's own cascade, the ones above its near plane on it
    const float reach = cascades.cascades[c].reach;
    const uint wide = cascades.cascades[c].wide;
    bool lit, dark;
    float widest;
    const bool clamped = cascade_bounds(minmax, own, reach, tan_radius, lit, dark, widest);
    // false: casters may be so high that their penumbrae come from further aside than the reach
    const bool all_around = reach < TAU_DIR_LIGHT_MINMAX_REACH || wide == c;
    if (all_around && lit) { return true; }
    if (all_around && dark)
    {
        vis = 0.0f;
        return true;
    }
    // how high the highest are, and those further aside: from the cascade that holds them
    if (wide != c && (clamped || !all_around))
    {
        bool lit_wide, dark_wide;
        float widest_wide;
        cascade_bounds(minmax, cascade_point(cascades, wide, pos, slope), TAU_DIR_LIGHT_SHADOW_REACH, tan_radius,
                       lit_wide, dark_wide, widest_wide);
        if (!all_around && lit && lit_wide) { return true; }
        if (!all_around && dark && dark_wide)
        {
            vis = 0.0f;
            return true;
        }
        widest = max(widest, widest_wide);
    }
    // the highest caster around bounds the penumbra: the search needs no more; + a gather's 1.5 texels
    if (widest / own.texel + 1.5f < 0.5f * reach)
    {
        float closer;
        cascade_bounds(minmax, own, widest / own.texel + 1.5f, tan_radius, lit, dark, closer);
        if (lit) { return true; }
        if (dark)
        {
            vis = 0.0f;
            return true;
        }
        widest = min(widest, closer);
    }
    const uint f = min(c + coarser_by(widest, own.texel), cascades.last);
    CascadePoint at = own;
    if (f != c) { at = cascade_point(cascades, f, pos, slope); }
    const float search = clamp(widest / at.texel, 1.5f, TAU_DIR_LIGHT_SHADOW_MAX_RADIUS);

    const float a = screen_noise(px, NOISE_SHADOW).x * (2.0f * PI);
    const float2x2 rot = float2x2(cos(a), -sin(a), sin(a), cos(a));
    Texture2D atlas = getTexture(m.atlas());
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 inv_atlas = cascades.inv_atlas;
    // the casters a ray does not decide, in two groups: far (x) are those nearly as high as the highest around, mid (y)
    // the rest; the mean width of each over the pixel's own texels and every other point of the disc
    const float fine = RAY_TEXELS * own.texel;
    const float split = max(search * at.texel * (1.0f / 1.5f), fine);
    float2 sum = 0.0f;
    float2 n = 0.0f;
    float4 k;
    // most sunlit pixels end here: nothing in front of them
    float front = cascade_nearest(atlas, smp, inv_atlas, own, 0.0f);
    for (uint i = 1; i < 5u; i++)
    {
        front = max(front, cascade_nearest(atlas, smp, inv_atlas, at, mul(rot, DISC8[i * 2u - 1u]) * search));
    }
    if (front <= 0.0f) { return false; }
    bool near_here = false;
    // the widest of the near casters'
    float near_width = 0.0f;
    bool covered = false;
    bool all_blocked = true;
    for (uint i = 0; i < 5u; i++)
    {
        const bool centre = i == 0u;
        const float2 o = centre ? float2(0.0f) : mul(rot, DISC8[i * 2u - 1u]) * search;
        const float4 w = max(cascade_blockers(atlas, smp, inv_atlas, centre ? own : at, o, k), 0.0f) * tan_radius;
        all_blocked = all_blocked && all(w > 0.0f);
        near_width = max(near_width, near_widest(w, fine));
        // beside the pixel's own texels too, as far as such a caster's penumbra and the gather reach
        if (centre || (f == c && search <= RAY_TEXELS + 1.5f)) { near_here = near_width > 0.0f; }
        if (centre) { covered = any(w > fine); }
        // further aside than its own penumbra reaches (+ the gather): the caster is not in front of the light
        const float4 there = w + 1.5f * at.texel;
        const float aside = length(o) * at.texel;
        const float4 far = float4(w > split && there >= aside);
        const float4 mid = float4(w > fine && w <= split && there >= aside);
        sum += float2(dot(w, far), dot(w, mid));
        n += float2(dot(far, 1.0f), dot(mid, 1.0f));
    }
    if (n.x + n.y == 0.0f)
    {
        if (!near_here) { return false; }
        // all of it blocked: inside a shadow, not at its edge
        if (all_blocked)
        {
            vis = 0.0f;
            return false;
        }
        ray = widest / tan_radius * 1.05f + 4.0f * own.texel + 0.1f;
        ray_width = near_width;
        return false;
    }

    // each group filtered at its mean width
    const bool has_far = n.x > 0.0f;
    float far_blocked = 0.0f;
    float mid_around = 0.0f;
    if (has_far)
    {
        const float radius = filter_disc(sum.x / n.x / at.texel);
        for (uint i = 0; i < 8u; i++)
        {
            const float4 w = max(cascade_blockers(atlas, smp, inv_atlas, at, mul(rot, DISC8[i]) * radius, k), 0.0f) *
                             tan_radius;
            near_width = max(near_width, near_widest(w, fine));
            far_blocked += dot(k, float4(w > split));
            const float4 mid = float4(w > fine && w <= split);
            sum.y += dot(w, mid);
            n.y += dot(mid, 1.0f);
            mid_around += dot(k, mid);
        }
    }
    vis = 1.0f - far_blocked / 8.0f;
    if (n.y > 0.0f && vis > 0.0f)
    {
        // where the far group covers the map nothing is known of the lower one: its share of the texels that show it,
        // and where hardly any do, of the wider disc's
        const float width = sum.y / n.y;
        const uint g = min(c + coarser_by(width, own.texel), f);
        if (g != f)
        {
            at = own;
            if (g != c) { at = cascade_point(cascades, g, pos, slope); }
        }
        const float radius = filter_disc(width / at.texel);
        float mid_blocked = 0.0f;
        float known = 0.0f;
        for (uint i = 0; i < 8u; i++)
        {
            const float4 w = max(cascade_blockers(atlas, smp, inv_atlas, at, mul(rot, DISC8[i]) * radius, k), 0.0f) *
                             tan_radius;
            near_width = max(near_width, near_widest(w, fine));
            const bool4 shows = !has_far || w <= split;
            known += dot(k, float4(shows));
            mid_blocked += dot(k, float4(shows && w > fine));
        }
        const float little = has_far ? 1.0f / 16.0f : 0.0f;
        // all of it blocked: the division may round past 1, and below 0 means no light reaches the surface
        vis *= max(1.0f - (mid_blocked + mid_around * little) / max(known + (8.0f - far_blocked) * little, 1e-4f), 0.0f);
    }
    // near casters here, or maybe hidden under the others: a ray as far as they reach, + a texel for the bias
    if (vis > 0.0f && (near_here || (covered && near_width > 0.0f)))
    {
        ray = fine / tan_radius + own.texel;
        ray_width = near_width;
    }
    return false;
}

// a light's faces: the cube faces of a point / tube / rect light (+x, -x, +y, -y, +z, -z), one face along a spot's
// axis; rendering and lookups share these (light_shadows.cpp face_basis / face_scale mirror them)
public void light_face_basis(Light light, uint face, out float3 fwd, out float3 right, out float3 up)
{
    if (light_is_spot(light)) { fwd = light.direction; }
    else
    {
        fwd = 0.0f;
        fwd[face >> 1] = (face & 1u) != 0u ? -1.0f : 1.0f;
    }
    const float3 ref = abs(fwd.y) < TAU_LIGHT_FACE_REF_LIMIT ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    right = normalize(cross(ref, fwd));
    up = cross(fwd, right);
}

// a face covers tan in [-scale, scale]: a cube face's 90 degrees, a spot's cone (capped), both + the filter border
public float light_face_scale(Light light)
{
    if (!light_is_spot(light)) { return globals.light_shadow_scale; }
    // cos of the outer cone angle
    const float c = -light.spot_offset / light.spot_scale;
    const float t = sqrt(max(1.0f - c * c, 0.0f)) / max(c, TAU_LIGHT_FACE_COS_MIN);
    return min(t, TAU_LIGHT_FACE_TAN_MAX) * globals.light_shadow_scale;
}

// the face a lookup towards d0 (from the light) reads: a spot's one, else the cube face of d0's major axis
public uint light_face_towards(Light light, float3 d0)
{
    const float3 ad = abs(d0);
    uint face = 0u;
    if (!light_is_spot(light))
    {
        face = ad.x >= ad.y && ad.x >= ad.z ? (d0.x < 0.0f ? 1u : 0u)
               : ad.y >= ad.z               ? (d0.y < 0.0f ? 3u : 2u)
                                            : (d0.z < 0.0f ? 5u : 4u);
    }
    return face;
}

// a face's near plane, receivers nearer are lit untested. 16 bits of 1 / z: a step at the range is 1 / 4 of the
// filter's bias (a texel) up to a range of 32 m, grows to the whole of it at 128 m
public float light_shadow_near(float range)
{ return clamp(range * (1.0f / 128.0f), TAU_LIGHT_SHADOW_NEAR, max(0.25f, range * (1.0f / 512.0f))); }

// a world point's clip position in a face (tile-local); a caster nearer than the near plane lands on it (depth clamp)
public float4 light_face_clip(Light light, uint face, float3 world)
{
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float3 d = world - light.position;
    const float z = dot(d, fwd);
    const float n = light_shadow_near(light.range);
    const float r = light.range;
    return float4(dot(d, right) / s, dot(d, up) / s, r * (z - n) / (r - n), z);
}

public float light_linear_depth(float d, float range)
{
    const float n = light_shadow_near(range);
    return n * range / max(range - d * (range - n), 1e-6f);
}

// its inverse: stored depth is monotonic in z, so a filter compares the raw texels against this once
float light_stored_depth(float z, float range)
{
    const float n = light_shadow_near(range);
    return (range - n * range / max(z, 1e-6f)) / (range - n);
}

// visibility of light at pos from its faces, false when it has none (the caller treats it as untested)
public bool local_shadow_map(Light light, float3 pos, float3 ng, out float vis)
{
    vis = 1.0f;
    if (light.shadow_tile == TAU_LIGHT_SHADOW_NONE || globals.light_shadow_atlas == TAU_BINDLESS_NONE) { return false; }
    const float3 d0 = pos - light.position;
    const uint face = light_face_towards(light, d0);
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float t = float(globals.light_shadow_tile);
    const float z0 = dot(d0, fwd);
    const float n_s = light_shadow_near(light.range);
    if (z0 <= n_s) { return true; }
    // a texel's world size at the receiver
    const float texel_w = 2.0f * s * z0 / t;
    const float3 d = d0 + ng * texel_w;
    const float z = dot(d, fwd);
    const float2 c = float2(dot(d, right), dot(d, up)) / (z * s);
    // outside a spot's cone (its light is ~0 there anyway)
    if (any(abs(c) > 1.0f)) { return true; }
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float tx = float(tiles_x);
    const float2 base = (float2(float(tile % tiles_x), float(tile / tiles_x)) + c * 0.5f + 0.5f) / tx;
    const float texel_uv = 1.0f / (t * tx);
    const float z_r = z - texel_w;
    // the receiver plane's stored depth per tap: across a flat receiver 1 / z is linear in the face's coordinates and
    // the stored depth linear in 1 / z, so at a tap offset o (texels) it is d_r + dot(grad, o); slope capped at ~78
    // degrees like the directional light's
    const float3 ng_f = float3(dot(ng, right), dot(ng, up), dot(ng, fwd));
    const float k_p = dot(ng, d);
    const float k_c = (k_p < 0.0f ? -1.0f : 1.0f) * max(abs(k_p), 0.2f * length(d));
    const float2 grad = (-n_s * light.range / (light.range - n_s)) * (ng_f.xy * s / k_c) * (2.0f / t);
    Texture2D atlas = getTexture(globals.light_shadow_atlas);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);

    // blockers are tested in stored depth, only their mean is linearised
    const float d_r = light_stored_depth(z_r, light.range);
    // every texel in reach in front of the receiver's plane: lit; every one behind it: every tap blocked
    if (globals.light_shadow_minmax != TAU_BINDLESS_NONE)
    {
        const float2 tc = base * (t * tx);
        float lo, hi;
        if (shadow_minmax(globals.light_shadow_minmax, TAU_LIGHT_SHADOW_MINMAX_CELL, 1u, tc, TAU_LIGHT_SHADOW_REACH, lo,
                          hi))
        {
            const float g_reach = (abs(grad.x) + abs(grad.y)) * TAU_LIGHT_SHADOW_REACH;
            if (lo >= d_r + g_reach) { return true; }
            if (hi < d_r - g_reach)
            {
                vis = 0.0f;
                return true;
            }
        }
    }
    float bsum = 0.0f;
    float bcnt = 0.0f;
    for (uint i = 0; i < 4; i++)
    {
        const float2 o = POISSON16[i * 4u] * 3.0f;
        const float4 dd = atlas.GatherRed(smp, base + o * texel_uv);
        const float4 blk = float4(dd < d_r + dot(grad, o));
        bsum += dot(dd, blk);
        bcnt += dot(blk, 1.0f);
    }
    if (bcnt == 0.0f) { return true; }
    const float z_b = light_linear_depth(bsum / bcnt, light.range);
    const float radius =
        clamp(light.radius * (z_r - z_b) / max(z_b, 1e-3f) / texel_w, 1.0f, TAU_LIGHT_SHADOW_MAX_RADIUS);
    float lit = 0.0f;
    for (uint i = 0; i < 8; i++)
    {
        const float2 o = POISSON16[i * 2u + 1u] * radius;
        const float4 dd = atlas.GatherRed(smp, base + o * texel_uv);
        lit += dot(float4(dd >= d_r + dot(grad, o)), 1.0f);
    }
    vis = lit / 32.0f;
    return true;
}

// local_shadow_map is 0 at every surface point in the box d0 .. d1 (from the light) that faces it: its early out
// against the atlas's min / max for all of them at once; k: at least |dot(normal, d)| over them. Conservative: false
// where the box spans faces or many cells
public bool local_shadow_blocks(Light light, float3 d0, float3 d1, float k)
{
    if (light.shadow_tile == TAU_LIGHT_SHADOW_NONE || globals.light_shadow_atlas == TAU_BINDLESS_NONE ||
        globals.light_shadow_minmax == TAU_BINDLESS_NONE)
    {
        return false;
    }
    const float3 mid = 0.5f * (d0 + d1), ext = 0.5f * (d1 - d0);
    const uint face = light_face_towards(light, mid);
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float t = float(globals.light_shadow_tile);
    const float n = light_shadow_near(light.range);
    // the box in the face's frame
    const float zm = dot(mid, fwd), ze = dot(ext, abs(fwd));
    const float z0 = zm - ze, z1 = zm + ze;
    if (z0 <= n) { return false; }
    const float2 cm = float2(dot(mid, right), dot(mid, up)) / s;
    const float2 ce = float2(dot(ext, abs(right)), dot(ext, abs(up))) / s;
    const float2 c0 = min((cm - ce) / z0, (cm - ce) / z1), c1 = max((cm + ce) / z0, (cm + ce) / z1);
    // all of it in this face: a cube's faces overlap past 1 / s, a spot's lookup is lit past its cone
    const float edge = light_is_spot(light) ? 1.0f - 4.0f / t : 1.0f / s;
    if (any(c0 < -edge) || any(c1 > edge)) { return false; }
    // the lookup's own offsets, along the normal and its bias: 2 texels together
    const float texel_w = 2.0f * s * z1 / t;
    const float z = z0 - 2.0f * texel_w;
    if (z <= n) { return false; }
    const float reach = TAU_LIGHT_SHADOW_REACH + 1.5f * z1 / z0 + 0.5f;
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float2 base = float2(float(tile % tiles_x), float(tile / tiles_x)) + 0.5f;
    const float cell = float(TAU_LIGHT_SHADOW_MINMAX_CELL);
    const int2 last = int2(uint(t) * tiles_x / TAU_LIGHT_SHADOW_MINMAX_CELL) - 1;
    const int2 a = clamp(int2(floor(((base + 0.5f * c0) * t - reach) / cell)), 0, last);
    const int2 b = clamp(int2(floor(((base + 0.5f * c1) * t + reach) / cell)), 0, last);
    if (any(b - a > 3)) { return false; }
    // the receiver plane's slope, as the lookup caps it
    const float slope = n * light.range / (light.range - n) * 1.4143f * s * (2.0f / t) /
                        max(k - texel_w, 0.2f * z);
    const float d_r = light_stored_depth(z, light.range) - slope * TAU_LIGHT_SHADOW_REACH;
    // the farthest depths of the cells a .. b, 2x2 at a time from the corners inwards
    Texture2D mm = getTexture(globals.light_shadow_minmax);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float inv = 1.0f / float(last.x + 1);
    const float2 g0 = float2(a + 1) * inv, g1 = float2(max(b, a + 1)) * inv;
    float4 far = mm.GatherGreen(smp, g0);
    if (any(b - a > 1))
    {
        far = max(far, mm.GatherGreen(smp, float2(g1.x, g0.y)));
        far = max(far, mm.GatherGreen(smp, float2(g0.x, g1.y)));
        far = max(far, mm.GatherGreen(smp, g1));
    }
    return all(far < d_r);
}

// one 2x2 gather (see dir_light_shadow_coarse). SURFACE: 1.5 texels along the normal and half a texel of bias, else a
// point in the medium, a texel; false when the light has no faces, vis 1
public bool local_shadow_coarse<let SURFACE : bool>(Light light, float3 pos, float3 ng, out float vis)
{
    vis = 1.0f;
    if (light.shadow_tile == TAU_LIGHT_SHADOW_NONE || globals.light_shadow_atlas == TAU_BINDLESS_NONE) { return false; }
    const float3 d0 = pos - light.position;
    const uint face = light_face_towards(light, d0);
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float t = float(globals.light_shadow_tile);
    const float z0 = dot(d0, fwd);
    if (z0 <= light_shadow_near(light.range)) { return true; }
    const float texel_w = 2.0f * s * z0 / t;
    const float3 d = SURFACE ? d0 + ng * (1.5f * texel_w) : d0;
    const float z = SURFACE ? dot(d, fwd) : z0;
    const float2 c = float2(dot(d, right), dot(d, up)) / (z * s);
    if (any(abs(c) > 1.0f)) { return true; }
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float2 base =
        (float2(float(tile % tiles_x), float(tile / tiles_x)) + c * 0.5f + 0.5f) / float(tiles_x);
    const float4 dd = getTexture(globals.light_shadow_atlas).GatherRed(getSampler(SAMPLER_LINEAR_CLAMP), base);
    vis = dot(float4(dd >= light_stored_depth(z - (SURFACE ? 0.5f : 1.0f) * texel_w, light.range)), 0.25f);
    return true;
}

// last frame's G-buffer as the directional light visibility history's guide at pos (geometric normal ng): depth within
// 3 % of where it was had it stood still, normals within ~37 deg
public GBufferGuide<false> dir_light_history_guide(uint prev_depth, uint prev_normal, float3 pos, float3 ng)
{
    const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    const GBufferGuide<false> g = { getTexture(prev_depth), getStorageImage(prev_normal), pclip.z / pclip.w, 0.03f, ng,
                                    0.8f };
    return g;
}
