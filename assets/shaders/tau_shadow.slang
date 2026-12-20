// directional light visibility from the cascades (dir_light_shadows.slang renders them), false outside every cascade
// (the caller traces):
//   dir_light_shadow_pcf: 5x5 texels in 9 bilinear compare taps
//   dir_light_shadow_pcss: a blocker search gives the mean blocker distance, the penumbra's half width is that distance
//     x tan(the directional light's angular radius); both steps take rotated Poisson taps, each a 2x2 gather; the
//     atlas's min / max pyramid decides fully lit and fully shadowed lookups without taps (exact)
// both with a normal offset, half a texel of depth bias and a receiver plane bias (taps clamped to the depth range)
// local lights' visibility from their atlas faces (light_shadows.slang renders them):
//   local_shadow_map: PCSS with the light's radius (4 blocker gathers, 8 filter gathers), the atlas's min / max
//     deciding fully lit and fully shadowed lookups without taps (exact)
module tau_shadow;

import tau_globals;
import tau_history;
import tau_lights;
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

public DirLightCascade dir_light_cascade(DirLightMaps m, uint c) { return ((DirLightCascades*)m.cascades()).cascades[c]; }
public DirLightCascade dir_light_cascade(uint c) { return dir_light_cascade(dir_light_maps(), c); }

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

// the receiver plane's depth slope in cascade clip space, dz = dot(grad, d_clip.xy): each tap compares against the
// plane at its own offset (a wide kernel on a sloped receiver otherwise finds the receiver itself)
float2 receiver_plane_grad(float4x4 m, float3 ng, float max_grad)
{
    const float3 t1 = normalize(cross(ng, abs(ng.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f)));
    const float3 t2 = cross(ng, t1);
    const float3 c1 = mul((float3x3)m, t1);
    const float3 c2 = mul((float3x3)m, t2);
    const float det = c1.x * c2.y - c1.y * c2.x;
    if (abs(det) < 1e-12f) { return 0.0f; }
    const float2 g = float2(c1.z * c2.y - c2.z * c1.y, c1.x * c2.z - c2.x * c1.z) / det;
    return clamp(g, -max_grad, max_grad);
}

// the first cascade whose drawn rect (inset by border uv) holds pos, -1: none; q: the offset position in its clip space
public int dir_light_cascade_at(DirLightMaps m, float3 pos, float3 ng, float border, out float4 q)
{
    q = 0.0f;
    if (m.cascades() == 0u) { return -1; }
    for (uint c = 0; c < TAU_DIR_LIGHT_CASCADES; c++)
    {
        const DirLightCascade sc = dir_light_cascade(m, c);
        q = mul(sc.view_proj, float4(pos + ng * sc.info.x, 1.0f));
        const float2 uv = q.xy * 0.5f + 0.5f;
        if (any(uv < sc.rect.xy + border) || any(uv > sc.rect.zw - border) || q.z <= 0.0f || q.z >= 1.0f) { continue; }
        return int(c);
    }
    return -1;
}

public int dir_light_cascade_at(float3 pos, float3 ng, float border, out float4 q)
{ return dir_light_cascade_at(dir_light_maps(), pos, ng, border, q); }

// optimized PCF (Castano 2013): 5x5 texels in 9 bilinear taps, each one gather compared and weighted by hand; fixed
// taps (nothing here leans on a temporal AA)
public bool dir_light_shadow_pcf(DirLightMaps m, float3 pos, float3 ng, out float vis)
{
    vis = 1.0f;
    const float res = float(globals.dir_light_shadow_res);
    const float texel_ndc = 2.0f / res;
    float4 q;
    const int ci = dir_light_cascade_at(m, pos, ng, 4.0f / res, q);
    if (ci < 0) { return false; }
    const uint c = uint(ci);
    const DirLightCascade sc = dir_light_cascade(m, c);
    const float2 uv = q.xy * 0.5f + 0.5f;
    const float z = q.z - 0.5f * sc.info.x / sc.info.y;
    const float2 grad = receiver_plane_grad(sc.view_proj, ng, 5.0f * (0.5f * res * sc.info.x) / sc.info.y) * texel_ndc;
    // texel coordinates in the 2x2 atlas, the cascade's quadrant added
    const float atlas_res = 2.0f * res;
    const float2 tc = (uv + float2(float(c & 1u), float(c >> 1u))) * res;
    float2 cb = floor(tc + 0.5f);
    const float2 s = tc + 0.5f - cb;
    cb -= 0.5f;
    const float2 w0 = 4.0f - 3.0f * s;
    const float2 w2 = 1.0f + 3.0f * s;
    const float2 o0 = (3.0f - 2.0f * s) / w0 - 2.0f;
    const float2 o1 = (3.0f + s) / 7.0f;
    const float2 o2 = s / w2 + 2.0f;
    const float2 ws[3] = { w0, float2(7.0f), w2 };
    const float2 os[3] = { o0, o1, o2 };
    Texture2D atlas = getTexture(m.atlas());
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    float sum = 0.0f;
    for (uint j = 0; j < 3; j++)
    {
        for (uint i = 0; i < 3; i++)
        {
            // the tap in texels from the cell's corner
            const float2 t = cb + float2(os[i].x, os[j].y);
            const float2 tf = t - 0.5f;
            const float2 fr = tf - floor(tf);
            const float4 d = atlas.GatherRed(smp, (floor(tf) + 1.0f) / atlas_res);
            // past the depth range the atlas holds its clear: nothing drawn there, lit
            const float zt = min(z + dot(grad, t - tc), 1.0f);
            // x (0,1), y (1,1), z (1,0), w (0,0)
            const float4 l = float4(d >= zt);
            const float b = lerp(lerp(l.w, l.z, fr.x), lerp(l.x, l.y, fr.x), fr.y);
            sum += ws[i].x * ws[j].y * b;
        }
    }
    vis = sum / 144.0f;
    return true;
}

public bool dir_light_shadow_pcf(float3 pos, float3 ng, out float vis)
{ return dir_light_shadow_pcf(dir_light_maps(), pos, ng, vis); }

// the GI's secondary shading (its samples average over many rays, cells and frames): the same normal offset and depth
// bias as the filters, one 2x2 gather at the centre; false outside every cascade (the caller traces)
public bool dir_light_shadow_coarse(float3 pos, float3 ng, out float vis)
{
    vis = 1.0f;
    float4 q;
    const int ci = dir_light_cascade_at(pos, ng, 2.0f / float(globals.dir_light_shadow_res), q);
    if (ci < 0) { return false; }
    const uint c = uint(ci);
    const DirLightCascade sc = dir_light_cascade(c);
    const float2 uv = q.xy * 0.5f + 0.5f;
    const float4 d = getTexture(globals.dir_light_atlas)
                         .GatherRed(getSampler(SAMPLER_LINEAR_CLAMP),
                                    (uv + float2(float(c & 1u), float(c >> 1u))) * 0.5f);
    vis = dot(float4(d >= q.z - 0.5f * sc.info.x / sc.info.y), 0.25f);
    return true;
}

// the depth range of every atlas texel within reach texels of tc (atlas texels): the 2x2 cells of the finest pyramid
// level (cell << level texels each) whose cell spans the reach's diameter; false: wider than the coarsest cell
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
    const int2 c1 = min(c0 + 1, last);
    const float2 m00 = mm.Load(int3(c0, int(level))).rg;
    const float2 m10 = mm.Load(int3(c1.x, c0.y, int(level))).rg;
    const float2 m01 = mm.Load(int3(c0.x, c1.y, int(level))).rg;
    const float2 m11 = mm.Load(int3(c1, int(level))).rg;
    lo = min(min(m00.x, m10.x), min(m01.x, m11.x));
    hi = max(max(m00.y, m10.y), max(m01.y, m11.y));
    return true;
}

// noise.x rotates the taps per pixel and frame (the filter pass's history averages them); width: the penumbra's full
// width in metres, 0 where no blocker was found; minmax: the pyramid's sampled id, 0: no early-out; need_width: a
// fully shadowed lookup still searches its blockers for the width
public bool dir_light_shadow_pcss(DirLightMaps m, float3 pos, float3 ng, float2 noise, uint minmax, bool need_width,
                                  out float vis, out float width)
{
    vis = 1.0f;
    width = 0.0f;
    const float res = float(globals.dir_light_shadow_res);
    const float cos_radius = globals.dir_light_cos;
    const float tan_radius = sqrt(max(1.0f - cos_radius * cos_radius, 0.0f)) / max(cos_radius, 1e-4f);
    const float texel_uv = 0.5f / res;
    const float texel_ndc = 2.0f / res;
    float4 q;
    const int ci = dir_light_cascade_at(m, pos, ng, TAU_DIR_LIGHT_SHADOW_REACH / res, q);
    if (ci < 0) { return false; }
    const uint c = uint(ci);
    const DirLightCascade sc = dir_light_cascade(m, c);
    const float a = noise.x * (2.0f * PI);
    const float2x2 rot = float2x2(cos(a), -sin(a), sin(a), cos(a));
    Texture2D atlas = getTexture(m.atlas());
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const float2 base = (q.xy * 0.5f + 0.5f + float2(float(c & 1u), float(c >> 1u))) * 0.5f;
    const float z = q.z - 0.5f * sc.info.x / sc.info.y;
    // world slope capped at 5 (~79 degrees): clip z spans info.y metres, clip xy res x texel / 2 per unit
    const float2 grad = receiver_plane_grad(sc.view_proj, ng, 5.0f * (0.5f * res * sc.info.x) / sc.info.y) * texel_ndc;
    // the blocker search over the largest penumbra considered (casters up to TAU_DIR_LIGHT_SHADOW_MAX_BLOCKER above)
    const float search =
        clamp(tan_radius * TAU_DIR_LIGHT_SHADOW_MAX_BLOCKER / sc.info.x, 1.5f, TAU_DIR_LIGHT_SHADOW_MAX_RADIUS);

    // every texel in reach in front of the receiver (each tap's plane depth included): no blocker; every texel up to
    // the widest filter behind it: every tap blocked
    bool shadowed = false;
    if (minmax != TAU_BINDLESS_NONE)
    {
        const float2 tc = base * (2.0f * res);
        const float g = abs(grad.x) + abs(grad.y);
        // a disc of POISSON16 x r gathers r x the longest tap + a gather's 1.5 texels around its centre
        const float reach_s = search * TAU_POISSON16_REACH + 1.5f;
        float lo, hi;
        if (shadow_minmax(minmax, TAU_DIR_LIGHT_MINMAX_CELL, TAU_DIR_LIGHT_MINMAX_LEVELS, tc, reach_s, lo, hi) &&
            lo >= z + g * reach_s)
        {
            return true;
        }
        if (shadow_minmax(minmax, TAU_DIR_LIGHT_MINMAX_CELL, TAU_DIR_LIGHT_MINMAX_LEVELS, tc, TAU_DIR_LIGHT_SHADOW_REACH,
                          lo, hi) &&
            hi < z - g * TAU_DIR_LIGHT_SHADOW_REACH)
        {
            vis = 0.0f;
            if (!need_width) { return true; }
            shadowed = true;
        }
    }

    // 8 of the 16 taps (every other one, so the disc stays covered): the search only needs the mean blocker depth
    float bsum = 0.0f;
    float bcnt = 0.0f;
    for (uint i = 0; i < 16; i += 2)
    {
        const float2 o = mul(rot, POISSON16[i]) * search;
        const float zt = min(z + dot(grad, o), 1.0f);
        const float4 d = atlas.GatherRed(smp, base + o * texel_uv);
        const float4 b = float4(d < zt);
        bsum += dot(zt - d, b);
        bcnt += b.x + b.y + b.z + b.w;
    }
    if (bcnt == 0.0f) { return true; }
    // the penumbra's half width = the distance to the mean blocker x tan(the directional light's angular radius)
    const float d_blk = bsum / bcnt * sc.info.y;
    const float radius = clamp(tan_radius * d_blk / sc.info.x, 1.0f, TAU_DIR_LIGHT_SHADOW_MAX_RADIUS);
    width = 2.0f * radius * sc.info.x;
    if (shadowed) { return true; }
    float lit = 0.0f;
    for (uint i = 0; i < 16; i++)
    {
        const float2 o = mul(rot, POISSON16[i]) * radius;
        const float4 d = atlas.GatherRed(smp, base + o * texel_uv);
        lit += dot(float4(d >= min(z + dot(grad, o), 1.0f)), 0.25f);
    }
    vis = lit / 16.0f;
    return true;
}

public bool dir_light_shadow_pcss(float3 pos, float3 ng, float2 noise, uint minmax, bool need_width, out float vis,
                                  out float width)
{ return dir_light_shadow_pcss(dir_light_maps(), pos, ng, noise, minmax, need_width, vis, width); }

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

// a world point's clip position in a face (tile-local)
public float4 light_face_clip(Light light, uint face, float3 world)
{
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float3 d = world - light.position;
    const float z = dot(d, fwd);
    const float n = TAU_LIGHT_SHADOW_NEAR;
    const float r = light.range;
    return float4(dot(d, right) / s, dot(d, up) / s, r * (z - n) / (r - n), z);
}

public float light_linear_depth(float d, float range)
{
    const float n = TAU_LIGHT_SHADOW_NEAR;
    return n * range / max(range - d * (range - n), 1e-6f);
}

// its inverse: stored depth is monotonic in z, so a filter compares the raw texels against this once
float light_stored_depth(float z, float range)
{
    const float n = TAU_LIGHT_SHADOW_NEAR;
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
    if (z0 <= TAU_LIGHT_SHADOW_NEAR) { return true; }
    // a texel's world size at the receiver
    const float texel_w = 2.0f * s * z0 / t;
    const float3 d = d0 + ng * (1.5f * texel_w);
    const float z = dot(d, fwd);
    const float2 c = float2(dot(d, right), dot(d, up)) / (z * s);
    // outside a spot's cone (its light is ~0 there anyway)
    if (any(abs(c) > 1.0f)) { return true; }
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float tx = float(tiles_x);
    const float2 base = (float2(float(tile % tiles_x), float(tile / tiles_x)) + c * 0.5f + 0.5f) / tx;
    const float texel_uv = 1.0f / (t * tx);
    const float z_r = z - 0.5f * texel_w;
    // the receiver plane's stored depth per tap: across a flat receiver 1 / z is linear in the face's coordinates and
    // the stored depth linear in 1 / z, so at a tap offset o (texels) it is d_r + dot(grad, o); slope capped at ~78
    // degrees like the directional light's
    const float3 ng_f = float3(dot(ng, right), dot(ng, up), dot(ng, fwd));
    const float k_p = dot(ng, d);
    const float k_c = (k_p < 0.0f ? -1.0f : 1.0f) * max(abs(k_p), 0.2f * length(d));
    const float n_s = TAU_LIGHT_SHADOW_NEAR;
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

// the GI's secondary shading (see dir_light_shadow_coarse): local_shadow_map's normal offset and bias, one 2x2 gather;
// false when the light has no faces
public bool local_shadow_coarse(Light light, float3 pos, float3 ng, out float vis)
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
    if (z0 <= TAU_LIGHT_SHADOW_NEAR) { return true; }
    const float texel_w = 2.0f * s * z0 / t;
    const float3 d = d0 + ng * (1.5f * texel_w);
    const float z = dot(d, fwd);
    const float2 c = float2(dot(d, right), dot(d, up)) / (z * s);
    if (any(abs(c) > 1.0f)) { return true; }
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float2 base =
        (float2(float(tile % tiles_x), float(tile / tiles_x)) + c * 0.5f + 0.5f) / float(tiles_x);
    const float z_r = z - 0.5f * texel_w;
    const float4 dd = getTexture(globals.light_shadow_atlas).GatherRed(getSampler(SAMPLER_LINEAR_CLAMP), base);
    float lit = 0.0f;
    for (uint k = 0; k < 4; ++k) { lit += light_linear_depth(dd[k], light.range) >= z_r ? 0.25f : 0.0f; }
    vis = lit;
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
