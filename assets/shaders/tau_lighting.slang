// the lights at a surface: the directional light, the local lights' loops and their visibility, through the BRDF
// (tau_brdf); raw radiance, the callers apply the exposure. The visit_* functions hand the same lights to a shaded
// class (tau_material.slang ILightContext)
module tau_lighting;

import tau_brdf;
import tau_fog;
import tau_globals;
import tau_lights;
import tau_ltc;
import tau_material;
import tau_shadow;
import tau_trace;
// TAU_SOFTWARE_RAYS for the compat lighting's callers
__exported import tau_tier;

#include "tau/rhi/shader_shared.h"

// roughness < 0: Lambert only
public float3 eval_any_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{ return roughness < 0.0f ? eval_diffuse_cos(n, l, albedo) : eval_brdf_cos(n, v, l, albedo, roughness, metallic); }
// lambert_brdf: Lambert only
public float3 eval_any_brdf_cos(float3 n, float3 v, float3 l, SurfaceBrdf b)
{ return b.roughness < 0.0f ? eval_diffuse_cos(n, l, b.albedo) : eval_brdf_cos(n, v, l, b); }

// off the surface along the geometric normal, scaled with the position's magnitude
public float3 offset_ray_origin(float3 p, float3 ng)
{
    const float scale = 1e-4f * max(1.0f, max(abs(p.x), max(abs(p.y), abs(p.z))));
    return p + ng * (2e-3f + scale);
}

// the surface a screen pixel's rays leave: its visibility-buffer id, whose drawn level may lie inside level 0 (what
// rays see) by up to that level's error; clusters 0: level 0 (a ray hit)
public struct DrawnLod
{
    public uint64_t clusters;
    public uint id;
}

public DrawnLod drawn_lod(uint64_t clusters, uint id)
{
    DrawnLod d;
    d.clusters = clusters;
    d.id = id;
    return d;
}

public DrawnLod no_drawn_lod() { return drawn_lod(0, TAU_VIS_NONE); }

// the drawn level's simplification error in metres, 0 at level 0
public float drawn_lod_error(DrawnLod d)
{
    if (d.clusters == 0 || d.id == TAU_VIS_NONE) { return 0.0f; }
    const uint2 c = ((uint2*)d.clusters)[d.id >> TAU_MESHLET_TRIANGLE_BITS];
    const uint lod = (c.y >> TAU_VIS_LOD_SHIFT) & 7u;
    if (lod == 0u) { return 0.0f; }
    Instance* inst = (Instance*)globals.instances + c.x;
    const float3x4 w = inst.world;
    // the longest axis's scale: columns of the rows
    const float3 sq = w[0].xyz * w[0].xyz + w[1].xyz * w[1].xyz + w[2].xyz * w[2].xyz;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    return part.lods[lod].error * sqrt(max(sq.x, max(sq.y, sq.z)));
}

// offset_ray_origin from level 0's surface (what the rays test) where the drawn level is simplified: a short ray back
// through the drawn surface from past its error finds it from outside on the pixel's instance; anything else (another
// instance, inside geometry: the start lay inside level 0, nothing): from the drawn surface
public float3 offset_ray_origin(float3 p, float3 ng, DrawnLod d)
{
    const float base = 2e-3f + 1e-4f * max(1.0f, max(abs(p.x), max(abs(p.y), abs(p.z))));
    const float err = drawn_lod_error(d);
    if (err <= base) { return p + ng * base; }
    const float3 o = p + ng * err;
    TraceHit hit;
    if (trace_closest(o, -ng, 2.0f * err, 0xFFu, hit) &&
        hit.instance == ((uint2*)d.clusters)[d.id >> TAU_MESHLET_TRIANGLE_BITS].x && hit_from_outside(hit))
    {
        return o - ng * (hit.t - base);
    }
    return p + ng * base;
}

// the cascades' filter (m's), else (or outside them) one ray towards the directional light
public float dir_light_visibility(DirLightMaps m, float3 pos, float3 ng, DrawnLod lod)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_pcf(m, pos, ng, vis)) { return vis; }
    }
    return trace_visible(offset_ray_origin(pos, ng, lod), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW)
               ? 1.0f
               : 0.0f;
}

// the directional light without its shadow, 0 below the geometric surface; ng: the geometric normal (terminator)
public float3 eval_dir_light_unshadowed(float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u) { return 0.0f; }
    const float3 l = globals.dir_light_direction.xyz;
    if (dot(ng, l) <= 0.0f) { return 0.0f; }
    return eval_any_brdf_cos(n, v, l, albedo, roughness, metallic) * globals.dir_light_illuminance.rgb;
}

// the directional light without its shadow, 0 below the geometric surface; ng: the geometric normal (terminator)
public float3 eval_dir_light_unshadowed(float3 ng, float3 n, float3 v, SurfaceBrdf b)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u) { return 0.0f; }
    const float3 l = globals.dir_light_direction.xyz;
    if (dot(ng, l) <= 0.0f) { return 0.0f; }
    return eval_any_brdf_cos(n, v, l, b) * globals.dir_light_illuminance.rgb;
}

// the shadowed directional light through the fog; ng: the geometric normal (ray offset, terminator); DENSE: through
// the dense volumes too
public float3 eval_dir_light_in<let DENSE : bool>(DirLightMaps m, float3 pos, float3 ng, float3 n, float3 v,
                                                  float3 albedo, float roughness, float metallic, DrawnLod lod)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, albedo, roughness, metallic);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility(m, pos, ng, lod);
    return vis > 0.0f
               ? dir_light * (vis * (DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos)))
               : 0.0f;
}

// the shadowed directional light through the fog where the cascades' filter (m's) answers; ng: the geometric normal
// (terminator); DENSE: through the dense volumes too. ray: it does not (no cascades, or pos outside them), the light
// facing the surface: nothing yet, eval_dir_light_ray's to add
public float3 eval_dir_light_maps<let DENSE : bool>(DirLightMaps m, float3 pos, float3 ng, float3 n, float3 v,
                                                    SurfaceBrdf b, out bool ray)
{
    ray = false;
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, b);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    float vis = 1.0f;
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) != 0u)
    {
        ray = (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) == 0u || !dir_light_shadow_pcf(m, pos, ng, vis);
        if (ray) { return 0.0f; }
    }
    return vis > 0.0f ? dir_light * (vis * dir_light_medium_t<DENSE>(pos)) : 0.0f;
}

// what eval_dir_light_maps left to a ray
public float3 eval_dir_light_ray<let DENSE : bool>(float3 pos, float3 ng, float3 n, float3 v, SurfaceBrdf b,
                                                   DrawnLod lod)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, b);
    if (all(dir_light <= 0.0f) ||
        !trace_visible(offset_ray_origin(pos, ng, lod), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW))
    {
        return 0.0f;
    }
    return dir_light * dir_light_medium_t<DENSE>(pos);
}

// both: the cascades' filter, else a ray
public float3 eval_dir_light_in<let DENSE : bool>(DirLightMaps m, float3 pos, float3 ng, float3 n, float3 v,
                                                  SurfaceBrdf b, DrawnLod lod)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, b);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility(m, pos, ng, lod);
    return vis > 0.0f ? dir_light * (vis * dir_light_medium_t<DENSE>(pos)) : 0.0f;
}

// one point/spot light's unshadowed BRDF x cos x incident radiance, 0 below the geometric surface; the medium between
// them is the caller's (light_medium_transmittance where the light arrives)
float3 point_light_shade(Light light, float3 pos, float3 ng, float3 n, float3 v, SurfaceBrdf b, out float3 l,
                         out float dist)
{
    float3 li = local_light_incident(light, pos, l, dist);
    if (all(li <= 0.0) || dot(ng, l) <= 0.0) { return 0.0; }
    return eval_any_brdf_cos(n, v, l, b) * li;
}

// one ray to a light's centre (l, dist towards it) from o
float local_light_ray(float3 o, float3 l, float dist)
{ return trace_visible(o, l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f; }

// a surface's shadow rays to the local lights: k the light's place in its cell's list, l and dist towards its centre
public interface ILightRays
{
    float visibility(uint k, float3 l, float dist);
}

// from a ray's hit or a transparent surface
public struct HitRays : ILightRays
{
    public float3 pos;
    public float3 ng;

    public float visibility(uint k, float3 l, float dist)
    { return local_light_ray(offset_ray_origin(pos, ng), l, dist); }
}

// from a screen pixel, whose drawn level is lod
public struct PixelRays : ILightRays
{
    public float3 pos;
    public float3 ng;
    public DrawnLod lod;

    public float visibility(uint k, float3 l, float dist)
    { return local_light_ray(offset_ray_origin(pos, ng, lod), l, dist); }
}

// what a light's shadow is read from: VIS_FILTER its atlas faces (a screen pixel, a reflection hit), VIS_COARSE one 2x2
// gather in them (the radiance cache), VIS_RAYS nothing (a probe capture: nothing that follows the camera); where they
// have no answer a ray
public static const int VIS_FILTER = 0;
public static const int VIS_COARSE = 1;
public static const int VIS_RAYS = 2;

float local_light_visibility<let VIS : int, R : ILightRays>(Light light, float3 pos, float3 ng, R rays, uint k,
                                                            float3 l, float dist)
{
    float vis;
    if (VIS == VIS_FILTER && local_shadow_map(light, pos, ng, vis)) { return vis; }
    if (VIS == VIS_COARSE && local_shadow_coarse<true>(light, pos, ng, vis)) { return vis; }
    return rays.visibility(k, l, dist);
}

// the directional light's medium where it arrives: DENSE through the dense volumes too
public float dir_light_medium_t<let DENSE : bool>(float3 pos)
{ return DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos); }

// a light's medium where it arrives: MEDIUM 1 the analytic one, 2 the dense volumes too
public float medium_t<let MEDIUM : int>(LightMedium lm, float3 pos, Light light, uint id)
{
    return MEDIUM == 2 ? light_medium_transmittance_dense(lm, pos, light, id)
                       : light_medium_transmittance(lm, pos, light.position, id);
}

// the tested lights' contribution-weighted visibility, what a light's untested share takes (1: nothing tested)
struct VisRatio
{
    float vis_lum;
    float all_lum;

    __init()
    {
        vis_lum = 0.0f;
        all_lum = 0.0f;
    }

    // a light of weight lum (its tested share included) and visibility vis
    [mutating]
    void add(float lum, float vis)
    {
        all_lum += lum;
        vis_lum += lum * vis;
    }

    // a light of weight lum, its tested share fd
    [mutating]
    void add_share(float lum, float vis, float fd)
    {
        all_lum += lum * fd;
        vis_lum += lum * vis * fd;
    }

    float ratio() { return all_lum > 0.0f ? vis_lum / all_lum : 1.0f; }
};

// a top-K entry: the luminance's bits (positive floats sort like them) over the light's list position
static const uint TOPK_INDEX_MASK = 0xFFFu;

// a light's untested share (1 - shadow_fade: no atlas faces, or fading): UNTESTED_RATIO takes the tested lights' ratio;
// UNTESTED_RAYS (the screen's untested switch) the brightest LightRefs.untested_rays shares at the pixel a ray each,
// the rest the ratio, which counts them; UNTESTED_BUDGET (a hit) a light without faces counts as tested (a ray) within
// the hit's shadow budget while TAU_LIGHT_REFS_UNTESTED is set, a fading share the ratio
public static const int UNTESTED_RATIO = 0;
public static const int UNTESTED_RAYS = 1;
public static const int UNTESTED_BUDGET = 2;

// the share of a light's visibility its test covers (UNTESTED_BUDGET; VIS_RAYS: all of it, a ray)
float light_tested_share<let VIS : int>(LightRefs r, Light light)
{
    if (VIS == VIS_RAYS) { return 1.0f; }
    return (r.flags & TAU_LIGHT_REFS_UNTESTED) != 0u && light.shadow_tile == TAU_LIGHT_SHADOW_NONE ? 1.0f
                                                                                                   : light.shadow_fade;
}

// UNTESTED_RAYS: the brightest untested shares, keys as top-K's sorted down (0: empty); a compare-swap chain over
// constant indices (registers, no local array)
struct UntestedTop
{
    uint key[TAU_LIGHT_UNTESTED_RAYS_MAX];

    __init()
    {
        [unroll]
        for (uint j = 0; j < TAU_LIGHT_UNTESTED_RAYS_MAX; ++j) { key[j] = 0u; }
    }

    // a share of luminance lum > 0 at list position k
    [mutating]
    void add(float lum, uint k)
    {
        uint x = (asuint(lum) & ~TOPK_INDEX_MASK) | k;
        [unroll]
        for (uint j = 0; j < TAU_LIGHT_UNTESTED_RAYS_MAX; ++j)
        {
            const uint m = max(key[j], x);
            x = min(key[j], x);
            key[j] = m;
        }
    }

    // the j-th brightest, 0: none
    uint at(uint j)
    {
        uint r = key[0];
        [unroll]
        for (uint i = 1; i < TAU_LIGHT_UNTESTED_RAYS_MAX; ++i) { r = j == i ? key[i] : r; }
        return r;
    }

    // the bit of list position k in a mask over the first n, 0: not among them
    uint bit(uint k, uint n)
    {
        uint b = 0u;
        [unroll]
        for (uint i = 0; i < TAU_LIGHT_UNTESTED_RAYS_MAX; ++i)
        {
            b |= i < n && (key[i] & TOPK_INDEX_MASK) == k ? 1u << i : 0u;
        }
        return b;
    }
};

// every local light the grid lists at pos, each tested (its atlas faces, else a ray), NO_SHADOW ones as they are.
// shadow_fade < 1 (a light gaining or losing its faces; 0 without them in the atlas's mode) leaves that share untested:
// it is scaled by the tested point/spot lights' contribution-weighted visibility, with UNTESTED the brightest few a ray
// each first (UNTESTED_RAYS). AREA = 0 compiles the area lights out (no slot holds one), MEDIUM = 0 the medium between
// the lights and pos (no light reaches into one), 2 the dense volumes too. tiles: the pixel's (no_light_tiles: none):
// the lights it leaves out would add nothing
public float3 eval_local_lights<let AREA : int, let MEDIUM : int, let UNTESTED : bool, R : ILightRays>(
    LightRefs r, LightTiles tiles, float3 pos, float3 ng, float3 n, float3 v, SurfaceBrdf b, R rays)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    if (lc.listed == 0u) { return 0.0f; }
    const uint2 kept = tiles.mask(lc.cell);

    // the medium's reads once, MEDIUM = 0: none
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    float3 sum = 0.0, rest = 0.0;
    VisRatio vr = VisRatio();
    UntestedTop top = UntestedTop();
    uint2 bits = kept & light_bits_below(lc.count);
    while (any(bits != 0u))
    {
        const uint k = light_bits_next(bits);
        const uint id = lc.id(k);
        Light light = lights[id];
        light.radius = capped_light_radius(r, id, light.radius);
        float3 l;
        float dist;
        float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        float fd = light.shadow_fade;
        float lum = luminance(c) * fd;
        float vis = fd > 0.0 ? local_light_visibility<VIS_FILTER>(light, pos, ng, rays, k, l, dist) : 1.0;
        // through the medium where it arrives (tested and visible, or an untested share)
        if (MEDIUM != 0 && (vis * fd > 0.0 || fd < 1.0))
        {
            c *= medium_t<MEDIUM>(lm, pos, light, id);
        }
        rest += c * (1.0 - fd);
        vr.add(lum, vis);
        sum += c * (vis * fd);
        if (UNTESTED && fd < 1.0)
        {
            const float lu = luminance(c) * (1.0 - fd);
            if (lu > 0.0) { top.add(lu, k); }
        }
    }
    if (UNTESTED)
    {
        // the brightest untested shares a ray each, out of the rest and into the ratio
        for (uint j = 0; j < r.untested_rays; ++j)
        {
            const uint key = top.at(j);
            if (key == 0u) { break; }
            const uint k = key & TOPK_INDEX_MASK;
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist);
            if (MEDIUM != 0) { c *= medium_t<MEDIUM>(lm, pos, light, id); }
            c *= 1.0 - light.shadow_fade;
            const float vis = rays.visibility(k, l, dist);
            rest = max(rest - c, 0.0);
            vr.add(luminance(c), vis);
            sum += c * vis;
        }
    }
    const float ratio = vr.ratio();
    sum += rest * ratio;
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        sum += eval_area_lights<VIS_FILTER, MEDIUM, UNTESTED ? UNTESTED_RAYS : UNTESTED_RATIO>(
            r, lc, kept, lm, pos, ng, n, v, b, rays, ratio);
    }
    return sum;
}

// the cell's area lights in kept (their bits, LightTiles), each tested like a point light at its centre; ratio: the
// point/spot lights' visibility for an untested share (UNTESTED_RAYS: a ray each instead); MEDIUM: through the medium
// lm (the caller's)
float3 eval_area_lights<let VIS : int, let MEDIUM : int, let UNTESTED : int, R : ILightRays>(
    LightRefs r, LightCell lc, uint2 kept, LightMedium lm, float3 pos, float3 ng, float3 n, float3 v, SurfaceBrdf b,
    R rays, float ratio)
{
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    float3 sum = 0.0;
    uint2 bits = kept & light_bits_below(lc.listed) & ~light_bits_below(lc.count);
    while (any(bits != 0u))
    {
        const uint k = light_bits_next(bits);
        const uint id = lc.id(k);
        const Light light = lights[id];
        float3 c = area_light_shade(light, shapes[id], pos, ng, n, v, b);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        const float3 to = light.position - pos;
        const float dist = length(to);
        const float3 l = to / max(dist, 1e-4);
        // < 1: fading in / out, the rest as untested
        const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
        const float vis = fd > 0.0 ? local_light_visibility<VIS>(light, pos, ng, rays, k, l, dist) : 1.0;
        float untested = ratio;
        if (UNTESTED == UNTESTED_RAYS && fd < 1.0) { untested = rays.visibility(k, l, dist); }
        const float arrives = vis * fd + (1.0 - fd) * untested;
        // through the medium from its centre
        if (MEDIUM == 0) { sum += c * arrives; }
        else if (arrives > 0.0) { sum += c * (arrives * medium_t<MEDIUM>(lm, pos, light, id)); }
    }
    return sum;
}

// DirectLight's shadow rays in passes of their own: a ray query in its kernels costs registers and occupancy at every
// pixel, traced or not. The local lights' (direct_light.slang cs_direct_rays) ahead of it, their results a mask a
// pixel, bit k the ray to its light cell's light k: the same rays from the same origin (the tested lights'
// without their BRDF test: a superset). The directional light's outside its cascades after it (cs_direct_dir_rays)

void mask_set(inout uint2 mask, uint bit)
{
    if (bit < 32u) { mask.x |= 1u << bit; }
    else { mask.y |= 1u << (bit - 32u); }
}

// local_shadow_map has an answer (its false: no faces, no atlas)
bool local_shadow_faces(Light light)
{ return light.shadow_tile != TAU_LIGHT_SHADOW_NONE && globals.light_shadow_atlas != TAU_BINDLESS_NONE; }

// the light may take a ray (direct_light_rays): a tested share without faces; untested: an untested share
public bool light_may_ray(Light light, bool untested)
{
    return (light.flags & TAU_LIGHT_NO_SHADOW) == 0u &&
           ((light.shadow_fade > 0.0 && !local_shadow_faces(light)) || (untested && light.shadow_fade < 1.0));
}

// offset_ray_origin once, at the first ray
struct LazyRayOrigin
{
    float3 pos;
    float3 ng;
    DrawnLod lod;
    float3 origin;
    bool ready;

    [mutating]
    float3 get()
    {
        if (!ready)
        {
            origin = offset_ray_origin(pos, ng, lod);
            ready = true;
        }
        return origin;
    }
}

// the rays eval_local_lights and its area lights take at a pixel, the untested shares' top K exactly
public uint2 direct_light_rays<let UNTESTED : bool>(LightRefs r, LightTiles tiles, float3 pos, float3 ng, float3 n,
                                                    float3 v, SurfaceBrdf b, DrawnLod lod)
{
    uint2 mask = 0u;
    LazyRayOrigin o = { pos, ng, lod, pos, false };
    if (r.count == 0u) { return mask; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    if (lc.listed == 0u) { return mask; }
    const uint2 kept = tiles.mask(lc.cell);
    LightMedium lm = no_light_medium();
    if (UNTESTED) { lm = light_medium(); }
    UntestedTop top = UntestedTop();
    // rays traced: an untested share's ray is its tested ray where both exist
    uint2 traced = 0u;
    uint2 bits = kept & light_bits_below(lc.count);
    while (any(bits != 0u))
    {
        const uint k = light_bits_next(bits);
        const uint id = lc.id(k);
        Light light = lights[id];
        if (!light_may_ray(light, UNTESTED)) { continue; }
        const float fd = light.shadow_fade;
        const bool tested = fd > 0.0 && !local_shadow_faces(light);
        light.radius = capped_light_radius(r, id, light.radius);
        float3 l;
        float dist;
        // point_light_shade's own early out
        if (all(local_light_incident(light, pos, l, dist) <= 0.0) || dot(ng, l) <= 0.0) { continue; }
        if (tested)
        {
            mask_set(traced, k);
            if (trace_visible(o.get(), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW)) { mask_set(mask, k); }
        }
        if (UNTESTED && fd < 1.0)
        {
            float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist);
            if (all(c <= 0.0)) { continue; }
            c *= medium_t<2>(lm, pos, light, id);
            const float lu = luminance(c) * (1.0 - fd);
            if (lu > 0.0) { top.add(lu, k); }
        }
    }
    if (UNTESTED)
    {
        for (uint j = 0; j < r.untested_rays; ++j)
        {
            const uint key = top.at(j);
            if (key == 0u) { break; }
            const uint k = key & TOPK_INDEX_MASK;
            if (light_bit(traced, k)) { continue; }
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            local_light_incident(light, pos, l, dist);
            if (trace_visible(o.get(), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW)) { mask_set(mask, k); }
        }
    }
    if ((r.flags & TAU_LIGHT_REFS_AREA) == 0u) { return mask; }
    bits = kept & light_bits_below(lc.listed) & ~light_bits_below(lc.count);
    while (any(bits != 0u))
    {
        const uint k = light_bits_next(bits);
        const Light light = lights[lc.id(k)];
        if (!light_may_ray(light, UNTESTED)) { continue; }
        const float3 to = light.position - pos;
        const float dist = length(to);
        const float3 l = to / max(dist, 1e-4);
        if (trace_visible(o.get(), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW)) { mask_set(mask, k); }
    }
    return mask;
}

// the GI's secondary shading (the radiance cache): Lambert, and coarse visibility, its samples averaged over many rays,
// cells and frames: one 2x2 gather in the directional light's cascades or a light's atlas face, else a ray

public float dir_light_visibility_coarse(DirLightMaps m, float3 pos, float3 ng)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_coarse(m, pos, ng, 2.0f, 0.5f, vis)) { return vis; }
    }
    return trace_visible(offset_ray_origin(pos, ng), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f
                                                                                                             : 0.0f;
}

public float3 eval_dir_light_coarse(DirLightMaps m, float3 pos, float3 ng, float3 n, float3 albedo)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, ng, lambert_brdf(albedo));
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility_coarse(m, pos, ng);
    return vis > 0.0f ? dir_light * (vis * fog_dir_light_transmittance_dense(pos)) : 0.0f;
}

// visibility in the medium (the froxels, the dense march): one 2x2 comparison, no normal offset and no filter (a froxel
// and its history are wider than a texel); beyond m's cascades lit, without cascades one ray. A view region without a
// set of its own (its count read back empty) reads the view's: no ray per cell, no lit cells in the fog's history
public float dir_light_visibility_volume(DirLightMaps m, float3 pos)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) == 0u)
    {
        return trace_visible(pos, globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
    }
    if (m.region != 0u && m.region_cascades == 0u) { m = dir_light_maps(); }
    float4 q;
    const int ci = dir_light_cascade_at(m, pos, 0.0f, 1.0f / float(globals.dir_light_shadow_res), q);
    if (ci < 0) { return 1.0f; }
    const uint c = uint(ci);
    const DirLightCascade sc = dir_light_cascade(m, c);
    const float2 uv = q.xy * 0.5f + 0.5f;
    const float4 d = getTexture(m.atlas())
                         .GatherRed(getSampler(SAMPLER_LINEAR_CLAMP),
                                    (uv + float2(float(c & 1u), float(c >> 1u))) * 0.5f);
    return dot(float4(d >= q.z - sc.info.x / sc.info.y), 0.25f);
}

// a local light's visibility in the medium: one 2x2 comparison in its atlas face; NO_SHADOW lights and, with the
// atlas, lights without faces count as unshadowed (their range bounds the leak); without the atlas a ray to its centre
public float local_light_visibility_volume(Light light, float3 pos)
{
    if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u) { return 1.0f; }
    const float3 d0 = pos - light.position;
    if (globals.light_shadow_atlas == TAU_BINDLESS_NONE)
    {
        const float dist = length(d0);
        return trace_visible(pos, -d0 / max(dist, 1e-4f), max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
    }
    if (light.shadow_tile == TAU_LIGHT_SHADOW_NONE) { return 1.0f; }
    const uint face = light_face_towards(light, d0);
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    const float z = dot(d0, fwd);
    if (z <= TAU_LIGHT_SHADOW_NEAR) { return 1.0f; }
    const float2 c = float2(dot(d0, right), dot(d0, up)) / (z * s);
    if (any(abs(c) > 1.0f)) { return 1.0f; }
    const float t = float(globals.light_shadow_tile);
    const uint tiles_x = globals.light_shadow_tiles_x;
    const uint tile = light.shadow_tile + face;
    const float2 base = (float2(float(tile % tiles_x), float(tile / tiles_x)) + c * 0.5f + 0.5f) / float(tiles_x);
    const float texel_w = 2.0f * s * z / t;
    const float4 dd = getTexture(globals.light_shadow_atlas).GatherRed(getSampler(SAMPLER_LINEAR_CLAMP), base);
    float lit = 0.0f;
    for (uint k = 0; k < 4; ++k) { lit += light_linear_depth(dd[k], light.range) >= z - texel_w ? 0.25f : 0.0f; }
    return lit;
}

float local_light_visibility_coarse(Light light, float3 pos, float3 ng, float3 l, float dist)
{
    float vis;
    if (local_shadow_coarse(light, pos, ng, vis)) { return vis; }
    return trace_visible(offset_ray_origin(pos, ng), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
}

// Lambert at a ray hit from every local light the grid lists at pos; with more shadowed lights than shadow_max the
// brightest shadow_max (by unshadowed luminance) are tested and the rest scaled by their contribution-weighted
// visibility, so lights behind walls do not leak in; NO_SHADOW ones as they are, an untested share (shadow_fade < 1)
// like the rest. VIS: the visibility kind (VIS_COARSE the radiance cache's)
public float3 eval_local_lights_lambert<let AREA : int, let VIS : int>(LightRefs r, float3 pos, float3 ng, float3 n,
                                                                         float3 albedo, uint shadow_max)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    const uint count = lc.count;
    // Lambert: no view direction
    const float3 v = ng;
    const SurfaceBrdf b = lambert_brdf(albedo);
    const LightMedium lm = light_medium();
    const HitRays rays = { pos, ng };

    float3 result;
    float ratio;
    if (shadow_max >= count)
    {
        float3 sum = 0.0f, rest = 0.0f;
        VisRatio vr = VisRatio();
        for (uint k = 0; k < count; ++k)
        {
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist);
            if (all(c <= 0.0f)) { continue; }
            if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                sum += c * light_medium_transmittance_dense(lm, pos, light, id);
                continue;
            }
            const float fd = light_tested_share<VIS>(r, light);
            const float lum = luminance(c) * fd;
            const float vis = fd > 0.0f ? local_light_visibility<VIS>(light, pos, ng, rays, k, l, dist) : 1.0f;
            // through the medium where it arrives
            if (vis * fd > 0.0f || fd < 1.0f) { c *= light_medium_transmittance_dense(lm, pos, light, id); }
            rest += c * (1.0f - fd);
            vr.add(lum, vis);
            sum += c * (vis * fd);
        }
        ratio = vr.ratio();
        result = sum + rest * ratio;
    }
    else
    {
        // pass 1: every light's unshadowed contribution summed, the brightest K testable ones kept (insertion into a
        // short sorted list); pass 2 re-evaluates those K with their test: N + K evaluations
        const uint k_max = min(shadow_max, TAU_GI_SHADOW_TOPK);
        uint top[TAU_GI_SHADOW_TOPK] = {};
        uint n_top = 0u;
        float3 total = 0.0f, unshadowed = 0.0f;
        for (uint k = 0; k < count; ++k)
        {
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist);
            if (all(c <= 0.0f)) { continue; }
            // the untested rest takes every light through the medium
            c *= light_medium_transmittance_dense(lm, pos, light, id);
            if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                unshadowed += c;
                continue;
            }
            total += c;
            if (k_max == 0u || !(light_tested_share<VIS>(r, light) > 0.0f)) { continue; }
            const float lum = luminance(c);
            if (!(lum > 0.0f)) { continue; }
            const uint key = (asuint(lum) & ~TOPK_INDEX_MASK) | (k & TOPK_INDEX_MASK);
            if (n_top == k_max && key <= top[n_top - 1u]) { continue; }
            uint j = n_top < k_max ? n_top++ : n_top - 1u;
            for (; j > 0u && top[j - 1u] < key; --j) { top[j] = top[j - 1u]; }
            top[j] = key;
        }

        float3 sum = 0.0f, tested = 0.0f;
        VisRatio vr = VisRatio();
        for (uint j = 0; j < n_top; ++j)
        {
            const uint k = top[j] & TOPK_INDEX_MASK;
            const float lum = asfloat(top[j] & ~TOPK_INDEX_MASK);
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            const float3 c = point_light_shade(light, pos, ng, n, v, b, l, dist) *
                             light_medium_transmittance_dense(lm, pos, light, id);
            const float fd = light_tested_share<VIS>(r, light);
            const float vis = local_light_visibility<VIS>(light, pos, ng, rays, k, l, dist);
            tested += c * fd;
            vr.add_share(lum, vis, fd);
            sum += c * (vis * fd);
        }
        ratio = vr.ratio();
        result = sum + max(total - tested, 0.0f) * ratio + unshadowed;
    }
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        result += eval_area_lights<VIS, 2, UNTESTED_BUDGET>(r, lc, ~0u, lm, pos, ng, n, v, b, rays, ratio);
    }
    return result;
}

LightSample light_sample(float3 l, float3 illuminance, float dist, float radius, uint kind, bool diffuse_only)
{
    LightSample s;
    s.l = l;
    s.illuminance = illuminance;
    s.visibility = 1.0;
    s.distance = dist;
    s.angular_radius = atan(radius / max(dist, 1e-4));
    s.kind = kind;
    s.diffuse_only = diffuse_only;
    return s;
}

// the directional light for a shaded class, unshadowed (visibility 0 below the geometric surface); false: no
// directional light
public bool dir_light_sample(float3 ng, out LightSample s)
{
    s = light_sample(globals.dir_light_direction.xyz, globals.dir_light_illuminance.rgb, 1e30, 0.0,
                     LIGHT_KIND_DIRECTIONAL, false);
    s.angular_radius = acos(globals.dir_light_cos);
    if (dot(ng, s.l) <= 0.0) { s.visibility = 0.0; }
    return (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u;
}

// the grid's light in slot id (loaded by the caller, its radius capped here) through the medium (MEDIUM: medium_t's),
// unshadowed (visibility 0 below the geometric surface); false: out of reach or an area light. The medium read per
// light: hoisted, it stays live across the class's inlined code and spills
bool point_light_sample<let MEDIUM : int>(LightRefs r, uint id, float3 pos, float3 ng, inout Light light,
                                          out LightSample s)
{
    light.radius = capped_light_radius(r, id, light.radius);
    float3 l = 0.0;
    float dist = 0.0;
    float3 li = light_is_area(light) ? float3(0.0) : local_light_incident(light, pos, l, dist);
    if (MEDIUM != 0 && any(li > 0.0)) { li *= medium_t<MEDIUM>(light_medium(), pos, light, id); }
    s = light_sample(l, li, dist, light.radius,
                     (light.flags & TAU_LIGHT_SPOT) != 0u ? LIGHT_KIND_SPOT : LIGHT_KIND_POINT, false);
    if (dot(ng, l) <= 0.0) { s.visibility = 0.0; }
    return any(li > 0.0);
}

// a ray hit's point / spot lights with more shadowed lights than shadow_max: the brightest shadow_max (unshadowed,
// Lambert weighted) tested, the rest at their visibility ratio (eval_local_lights_lambert's split); NO_SHADOW and
// below-surface ones as they are. Returns the ratio
float visit_top_lights<let VIS : int, let MEDIUM : int, V : ILightVisitor, R : ILightRays>(
    LightRefs r, LightCell lc, float3 pos, float3 ng, float3 n, R rays, uint shadow_max, inout V v)
{
    Light* lights = (Light*)r.lights;
    const uint count = lc.count;
    const uint k_max = min(shadow_max, TAU_GI_SHADOW_TOPK);
    uint top[TAU_GI_SHADOW_TOPK] = {};
    uint n_top = 0u;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = lc.id(k);
        Light light = lights[id];
        LightSample s;
        if (!point_light_sample<MEDIUM>(r, id, pos, ng, light, s)) { continue; }
        if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            v.light(s);
            continue;
        }
        if (k_max == 0u || !(light_tested_share<VIS>(r, light) > 0.0)) { continue; }
        const float lum = luminance(s.illuminance) * saturate(dot(n, s.l));
        if (!(lum > 0.0)) { continue; }
        const uint key = (asuint(lum) & ~TOPK_INDEX_MASK) | (k & TOPK_INDEX_MASK);
        if (n_top == k_max && key <= top[n_top - 1u]) { continue; }
        uint j = n_top < k_max ? n_top++ : n_top - 1u;
        for (; j > 0u && top[j - 1u] < key; --j) { top[j] = top[j - 1u]; }
        top[j] = key;
    }

    // the K tested: only the direction for their test
    float top_vis[TAU_GI_SHADOW_TOPK];
    VisRatio vr = VisRatio();
    for (uint j = 0; j < n_top; ++j)
    {
        const uint k = top[j] & TOPK_INDEX_MASK;
        const float lum = asfloat(top[j] & ~TOPK_INDEX_MASK);
        const uint id = lc.id(k);
        Light light = lights[id];
        light.radius = capped_light_radius(r, id, light.radius);
        float3 l;
        float dist;
        light_towards(light, pos, l, dist);
        const float vis = local_light_visibility<VIS>(light, pos, ng, rays, k, l, dist);
        top_vis[j] = vis;
        vr.add_share(lum, vis, light_tested_share<VIS>(r, light));
    }
    const float ratio = vr.ratio();

    for (uint k = 0; k < count; ++k)
    {
        const uint id = lc.id(k);
        Light light = lights[id];
        // emitted by the first pass
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
        LightSample s;
        if (!point_light_sample<MEDIUM>(r, id, pos, ng, light, s) || s.visibility <= 0.0) { continue; }
        s.visibility = ratio;
        for (uint j = 0; j < n_top; ++j)
        {
            if ((top[j] & TOPK_INDEX_MASK) != k) { continue; }
            const float fd = light_tested_share<VIS>(r, light);
            s.visibility = top_vis[j] * fd + (1.0 - fd) * ratio;
        }
        v.light(s);
    }
    return ratio;
}

// eval_local_lights' lights and visibility for a shaded class. A light's untested share (fading, or without atlas
// tiles) takes the tested lights' visibility ratio, weighted by Lambert here (the class's response is unknown): those
// lights wait for a second loop, the area lights come last. shadow_max: the shadowed point / spot lights tested (~0u
// on screen: all), VIS: the visibility kind (VIS_FILTER on screen); MEDIUM: medium_t's (0:
// no light reaches into the medium); UNTESTED: UNTESTED_RATIO / _RAYS on screen, _BUDGET at hits. tiles: the pixel's
// (no_light_tiles: none): a light the tile leaves out has visibility 0, without a lookup (the class sees it: it may
// light its dark side)
public void visit_local_lights<let AREA : int, let VIS : int, let MEDIUM : int, let UNTESTED : int,
                               V : ILightVisitor, R : ILightRays>(LightRefs r, LightTiles tiles, float3 pos, float3 ng,
                                                                  float3 n, R rays, uint shadow_max, inout V v)
{
    if (r.count == 0u) { return; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    const uint count = lc.count;
    const uint2 kept = tiles.mask(lc.cell);

    float ratio = 1.0;
    if (shadow_max < count)
    {
        ratio = visit_top_lights<VIS, MEDIUM>(r, lc, pos, ng, n, rays, shadow_max, v);
    }
    else
    {
        VisRatio vr = VisRatio();
        UntestedTop top = UntestedTop();
        bool deferred = false;
        for (uint k = 0; k < count; ++k)
        {
            const uint id = lc.id(k);
            Light light = lights[id];
            LightSample s;
            if (!point_light_sample<MEDIUM>(r, id, pos, ng, light, s)) { continue; }
            if (!light_bit(kept, k)) { s.visibility = 0.0; }
            if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                v.light(s);
                continue;
            }
            const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility<VIS>(light, pos, ng, rays, k, s.l, s.distance) : 1.0;
            const float lambert = luminance(s.illuminance) * saturate(dot(n, s.l));
            vr.add(lambert * fd, vis);
            if (fd >= 1.0)
            {
                s.visibility = vis;
                v.light(s);
            }
            else
            {
                deferred = true;
                if (UNTESTED == UNTESTED_RAYS && lambert * (1.0 - fd) > 0.0) { top.add(lambert * (1.0 - fd), k); }
            }
        }
        // UNTESTED_RAYS: the brightest untested shares a ray each, bit j of rayed set where the j-th's arrives
        uint n_top = 0u, rayed = 0u;
        if (UNTESTED == UNTESTED_RAYS)
        {
            for (; n_top < r.untested_rays; ++n_top)
            {
                const uint key = top.at(n_top);
                if (key == 0u) { break; }
                const uint k = key & TOPK_INDEX_MASK;
                const uint id = lc.id(k);
                Light light = lights[id];
                float3 l;
                float dist;
                light_towards(light, pos, l, dist);
                const float vis = rays.visibility(k, l, dist);
                rayed |= vis > 0.0 ? 1u << n_top : 0u;
                vr.add(asfloat(key & ~TOPK_INDEX_MASK), vis);
            }
        }
        ratio = vr.ratio();
        if (deferred)
        {
            for (uint k = 0; k < count; ++k)
            {
                const uint id = lc.id(k);
                Light light = lights[id];
                const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
                // emitted by the first loop: the flags before the sample
                if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u || fd >= 1.0) { continue; }
                LightSample s;
                if (!point_light_sample<MEDIUM>(r, id, pos, ng, light, s) || s.visibility <= 0.0) { continue; }
                const float vis =
                    fd > 0.0 ? local_light_visibility<VIS>(light, pos, ng, rays, k, s.l, s.distance) : 1.0;
                float untested = ratio;
                if (UNTESTED == UNTESTED_RAYS)
                {
                    const uint b = top.bit(k, n_top);
                    if (b != 0u) { untested = (rayed & b) != 0u ? 1.0 : 0.0; }
                }
                s.visibility = vis * fd + (1.0 - fd) * untested;
                v.light(s);
            }
        }
    }
    if (AREA == 0 || (r.flags & TAU_LIGHT_REFS_AREA) == 0u) { return; }

    LightShape* shapes = (LightShape*)r.shapes;
    for (uint k = count; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        float3 l, li;
        float dist;
        bool below;
        if (!area_light_facing(light, shapes[id], pos, ng, l, dist, li, below)) { continue; }
        if (MEDIUM != 0) { li *= medium_t<MEDIUM>(light_medium(), pos, light, id); }
        // the disc of the same area
        LightSample s = light_sample(l, li, dist, sqrt(light_area(light) / PI), LIGHT_KIND_AREA,
                                     (light.flags & TAU_LIGHT_DIFFUSE_ONLY) != 0u);
        if (below || !light_bit(kept, k)) { s.visibility = 0.0; }
        else if ((light.flags & TAU_LIGHT_NO_SHADOW) == 0u)
        {
            const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility<VIS>(light, pos, ng, rays, k, l, dist) : 1.0;
            float untested = ratio;
            if (UNTESTED == UNTESTED_RAYS && fd < 1.0) { untested = rays.visibility(k, l, dist); }
            s.visibility = vis * fd + (1.0 - fd) * untested;
        }
        v.light(s);
    }
}

// the medium's source function off the froxel grid at p (a GI ray's fog): albedo x (the directional light at coarse
// visibility / 4 pi + the mean radiance gi) + emission / sigma_t, x exposure (gi is already); no local lights
public float3 fog_source(FogData* f, float3 p, float3 gi, float exposure)
{
    const FogMedium m = fog_medium(f, p);
    if (m.sigma_t <= 1e-6f) { return 0.0f; }
    const float3 to_light = globals.dir_light_direction.xyz;
    float3 lit = gi;
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u && to_light.y > -0.1f && f.dir_light_volumetric > 0.0f)
    {
        const float vis = dir_light_visibility_coarse(dir_light_maps(), p, to_light);
        if (vis > 0.0f)
        {
            lit += globals.dir_light_illuminance.xyz *
                   (vis * fog_dir_light_transmittance_dense(p) * f.dir_light_volumetric * exposure / (4.0f * PI));
        }
    }
    return (m.sigma_s * lit + m.emission * exposure) / m.sigma_t;
}

// the directional light a ray's medium scatters into it at world point at (fog_ray's p on the ray along unit dir): raw,
// at coarse visibility. Per ray, not in the froxels' source: the phase towards the ray makes a shaft seen from the side
// half as bright as an isotropic one
public float3 fog_dir_source(FogData* f, FogPoint p, float3 at, float3 dir)
{
    const float3 to_light = globals.dir_light_direction.xyz;
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u || to_light.y <= -0.1f || f.dir_light_volumetric <= 0.0f)
    {
        return 0.0f;
    }
    if (p.u >= p.kept) { return 0.0f; }
    const float vis = dir_light_visibility_coarse(dir_light_maps(), at, to_light);
    if (vis <= 0.0f) { return 0.0f; }
    return p.albedo * globals.dir_light_illuminance.xyz *
           (vis * fog_dir_light_transmittance_dense(at) * f.dir_light_volumetric * hg_phase(dot(to_light, dir), p.g) /
            p.kept);
}

// the local lights a ray's medium scatters into it at world point at (as fog_dir_source): raw. One of four
// taken evenly from the point's cell, drawn by what it would scatter unshadowed, through its shadow and the medium. The
// peak beside a light is spread over a tenth of the ray's length: a point drawn there is a firefly
float3 fog_local_source(FogData* f, FogPoint p, float3 at, float3 dir)
{
    const LightRefs r = f.lights;
    if (r.count == 0u || p.u >= p.kept) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    const LightCell lc = light_cell_all_kinds(r, at);
    float u = p.u / p.kept;
    float sum = 0.0f;
    float3 c = 0.0f;
    uint drawn = ~0u;
    const uint count = min(lc.listed, 4u);
    const float stride = float(lc.listed) / float(max(count, 1u));
    const float shift = frac(u * 1024.0f);
    for (uint k = 0u; k < count; ++k)
    {
        const uint id = lc.id(min(uint((float(k) + shift) * stride), lc.listed - 1u));
        float3 l;
        float dist;
        const float3 li = local_light_incident_medium(lights[id], at, l, dist);
        if (all(li <= 0.0f)) { continue; }
        const float near = dist * dist / max(dist * dist + 0.01f * p.s * p.s, 1e-12f);
        const float3 s = li * (hg_phase(dot(l, dir), p.g) * shapes[id].volumetric * near);
        const float y = luminance(s);
        if (y <= 0.0f) { continue; }
        sum += y;
        const float share = y / sum;
        if (u < share)
        {
            u /= share;
            c = s / y;
            drawn = id;
        }
        else { u = (u - share) / max(1.0f - share, 1e-6f); }
    }
    if (drawn == ~0u) { return 0.0f; }
    const Light light = lights[drawn];
    float vis = 1.0f;
    if ((light.flags & TAU_LIGHT_NO_SHADOW) == 0u)
    {
        // no ray of its own: dark without the atlas
        if (globals.light_shadow_atlas == TAU_BINDLESS_NONE) { return 0.0f; }
        local_shadow_coarse<false>(light, at, 0.0f, vis);
        if (vis <= 0.0f) { return 0.0f; }
    }
    vis *= light_medium_transmittance_dense(light_medium(), at, light, drawn);
    return p.albedo * c * (sum * stride * vis / p.kept);
}

// the rest of the medium's source function where the froxels hold none (off the grid): the local lights, the mean
// radiance gi (x exposure) and emission
public float3 fog_source(FogData* f, FogPoint p, float3 at, float3 dir, float3 gi, float exposure)
{ return p.albedo * gi + (fog_local_source(f, p, at, dir) + p.emission) * exposure; }

// a ray's light L from its hit t out (TAU_FOG_FAR: the sky) through the fog to origin, for the world data (x the world
// exposure): L T + J (1 - T), J last frame's froxel source at a random point of the ray (u: noise, fog_ray), FAR_SIDES
// the virtual grid's cells of region's world; off the grid the medium there lit by the directional light and the mean
// radiance gi. The multiple scattering builds up through the probe <-> cache loop as the bounces do
public float3 through_fog_prev<let FAR_SIDES : bool>(FogData* f, float3 origin, float3 dir, float t, float u,
                                                     uint region, float3 L, float3 gi, float world_exposure)
{
    FogPoint p;
    const float T = exp(-fog_ray(f, origin, dir, t, u, p));
    const float3 at = origin + dir * p.s;
    float3 J;
    if (FAR_SIDES ? world_source_prev(f, at, region, J)
                  : (f.flags & TAU_FOG_SOURCE_PREV) != 0u && froxel_source(f, at, J))
    {
        J *= world_exposure / max(globals.prev_exposure, 1e-30f);
    }
    else { J = fog_source(f, p, at, dir, gi, world_exposure); }
    if (T < 1.0f) { J += fog_dir_source(f, p, at, dir) * world_exposure; }
    return L * T + J * (1.0f - T);
}
