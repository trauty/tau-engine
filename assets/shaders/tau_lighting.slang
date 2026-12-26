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

// one point/spot light's unshadowed BRDF x cos x incident radiance, 0 below the geometric surface; the medium between
// them is the caller's (light_medium_transmittance where the light arrives)
float3 point_light_shade(Light light, float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness,
                         float metallic, out float3 l, out float dist)
{
    float3 li = local_light_incident(light, pos, l, dist);
    if (all(li <= 0.0) || dot(ng, l) <= 0.0) { return 0.0; }
    return eval_any_brdf_cos(n, v, l, albedo, roughness, metallic) * li;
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

// one ray to a light's centre (l, dist towards it)
float local_light_ray(float3 pos, float3 ng, DrawnLod lod, float3 l, float dist)
{
    return trace_visible(offset_ray_origin(pos, ng, lod), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f
                                                                                                           : 0.0f;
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

// the light's atlas faces where it has them, else one ray to its centre
float local_light_visibility(Light light, float3 pos, float3 ng, DrawnLod lod, float3 l, float dist)
{
    float vis;
    if (local_shadow_map(light, pos, ng, vis)) { return vis; }
    return local_light_ray(pos, ng, lod, l, dist);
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

// a ray hit's local light visibility: VIS_FILTER the screen's (atlas faces, else a ray), VIS_COARSE the GI's one 2x2
// gather (the radiance cache), VIS_RAYS a ray each, every tested light wholly (a probe capture: nothing that follows
// the camera)
public static const int VIS_FILTER = 0;
public static const int VIS_COARSE = 1;
public static const int VIS_RAYS = 2;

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
// the lights and pos (no light reaches into one), 2 the dense volumes too
public float3 eval_local_lights<let AREA : int, let MEDIUM : int, let UNTESTED : bool>(LightRefs r, float3 pos,
                                                                                       float3 ng, float3 n, float3 v,
                                                                                       float3 albedo, float roughness,
                                                                                       float metallic, DrawnLod lod)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    // ALL_SLOTS is never set (the grid's no-culling mode replaced it): register ballast, without its branch the area
    // kernels drop to 72-80 registers and spill more (PLAN Open)
    const LightCell lc = light_cell_or_all_slots(r, pos);

    // the medium's reads once, MEDIUM = 0: none
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    float3 sum = 0.0, rest = 0.0;
    VisRatio vr = VisRatio();
    UntestedTop top = UntestedTop();
    for (uint k = 0; k < lc.count; ++k)
    {
        const uint id = lc.id(k);
        Light light = lights[id];
        if (lc.every && light_is_area(light)) { continue; }
        light.radius = capped_light_radius(r, id, light.radius);
        float3 l;
        float dist;
        float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        float fd = light.shadow_fade;
        float lum = luminance(c) * fd;
        float vis = fd > 0.0 ? local_light_visibility(light, pos, ng, lod, l, dist) : 1.0;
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
            const uint id = lc.id(key & TOPK_INDEX_MASK);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
            if (MEDIUM != 0) { c *= medium_t<MEDIUM>(lm, pos, light, id); }
            c *= 1.0 - light.shadow_fade;
            const float vis = local_light_ray(pos, ng, lod, l, dist);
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
            r, lc, lm, lc.every ? 0u : lc.count, lc.listed, pos, ng, n, v, albedo, roughness, metallic, lod, ratio);
    }
    return sum;
}

// the cell's area lights (k in [k0, k1); every slot: the others skipped), each tested like a point light at its
// centre; ratio: the point/spot lights' visibility for an untested share (UNTESTED_RAYS: a ray each instead);
// VIS: the hits' visibility kind (VIS_FILTER on screen); MEDIUM: through the medium lm (the caller's)
float3 eval_area_lights<let VIS : int, let MEDIUM : int, let UNTESTED : int>(LightRefs r, LightCell lc,
                                                                                LightMedium lm, uint k0, uint k1,
                                                                                float3 pos, float3 ng, float3 n,
                                                                                float3 v, float3 albedo,
                                                                                float roughness, float metallic,
                                                                                DrawnLod lod, float ratio)
{
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    float3 sum = 0.0;
    for (uint k = k0; k < k1; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        if (lc.every && !light_is_area(light)) { continue; }
        float3 c = area_light_shade(light, shapes[id], pos, ng, n, v, albedo, roughness, metallic);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        const float3 to = light.position - pos;
        const float dist = length(to);
        // < 1: fading in / out, the rest as untested
        const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
        const float3 l = to / max(dist, 1e-4);
        float vis = 1.0;
        if (fd > 0.0)
        {
            vis = VIS == VIS_COARSE ? local_light_visibility_coarse(light, pos, ng, l, dist)
                  : VIS == VIS_RAYS ? local_light_ray(pos, ng, lod, l, dist)
                                    : local_light_visibility(light, pos, ng, lod, l, dist);
        }
        float untested = ratio;
        if (UNTESTED == UNTESTED_RAYS && fd < 1.0) { untested = local_light_ray(pos, ng, lod, l, dist); }
        const float arrives = vis * fd + (1.0 - fd) * untested;
        // through the medium from its centre
        if (MEDIUM == 0) { sum += c * arrives; }
        else if (arrives > 0.0) { sum += c * (arrives * medium_t<MEDIUM>(lm, pos, light, id)); }
    }
    return sum;
}

// compat (no ray queries): DirectLight's shadow rays in a pass of their own (direct_light.slang cs_direct_rays), the
// plain lighting reading their results from a mask a pixel: bit k the ray to its light cell's light k, bit
// TAU_DIRECT_RAYS_DIR_LIGHT_BIT the directional light's. The ray pass traces the same rays from the same origin
// (the tested lights' without their BRDF test: a superset), so the masked copies below light alike; change both

public float mask_visibility(uint2 mask, uint bit)
{ return ((bit < 32u ? mask.x >> bit : mask.y >> (bit - 32u)) & 1u) != 0u ? 1.0f : 0.0f; }

// the lighting's, read only where it needs a bit (pixels taking no ray have no mask)
float mask_visibility(uint2* mask, uint bit) { return mask_visibility(*mask, bit); }

void mask_set(inout uint2 mask, uint bit)
{
    if (bit < 32u) { mask.x |= 1u << bit; }
    else { mask.y |= 1u << (bit - 32u); }
}

// local_shadow_map has an answer (its false: no faces, no atlas)
bool local_shadow_faces(Light light)
{ return light.shadow_tile != TAU_LIGHT_SHADOW_NONE && globals.light_shadow_atlas != TAU_BINDLESS_NONE; }

// dir_light_visibility traces at pos: shadows on, outside the cascades' filter (dir_light_shadow_pcf's 4 texel border,
// a margin over it: DirectLight's position may round apart from this kernel's); the surface facing the light
// (eval_dir_light_unshadowed's test without the BRDF)
bool dir_light_ray_needed(DirLightMaps m, float3 pos, float3 ng)
{
    const uint need = TAU_DIR_LIGHT_VALID | TAU_DIR_LIGHT_SHADOWS;
    if ((globals.dir_light_flags & need) != need || dot(ng, globals.dir_light_direction.xyz) <= 0.0f) { return false; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) == 0u) { return true; }
    float4 q;
    return dir_light_cascade_at(m, pos, ng, 4.05f / float(globals.dir_light_shadow_res), q) < 0;
}

// cs_direct_rays_lights: the rays a light slot may take at some pixel (a superset of direct_light_rays' choice): bit 0
// a tested share without faces, bit 1 an untested share
public uint light_ray_kinds(Light light)
{
    if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u) { return 0u; }
    const float fd = light.shadow_fade;
    return (fd > 0.0 && !local_shadow_faces(light) ? 1u : 0u) | (fd < 1.0 ? 2u : 0u);
}

// cs_direct_rays_lights' words: a light slot's bit
bool light_may_ray(uint* words, uint id) { return ((words[2u + (id >> 5)] >> (id & 31u)) & 1u) != 0u; }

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

// the rays eval_dir_light_in<DENSE> (dir_light: no filtered visibility), eval_local_lights<AREA, MEDIUM, UNTESTED> and
// its area lights trace at a pixel, the untested shares' top K exactly; words: cs_direct_rays_lights' (only the slots
// it marks can take a ray, none without its kinds); dm: the pixel's cascades
public uint2 direct_light_rays<let AREA : int, let MEDIUM : int, let UNTESTED : bool>(
    LightRefs r, uint* words, bool dir_light, DirLightMaps dm, float3 pos, float3 ng, float3 n, float3 v,
    float3 albedo, float roughness, float metallic, DrawnLod lod)
{
    uint2 mask = 0u;
    LazyRayOrigin o = { pos, ng, lod, pos, false };
    if (dir_light && dir_light_ray_needed(dm, pos, ng) &&
        trace_visible(o.get(), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW))
    {
        mask_set(mask, TAU_DIRECT_RAYS_DIR_LIGHT_BIT);
    }
    if (r.count == 0u || (words[0] == 0u && !(UNTESTED && words[1] != 0u))) { return mask; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0 && UNTESTED) { lm = light_medium(); }
    UntestedTop top = UntestedTop();
    // rays traced: an untested share's ray is its tested ray where both exist
    uint2 traced = 0u;
    for (uint k = 0; k < lc.count; ++k)
    {
        const uint id = lc.id(k);
        if (!light_may_ray(words, id)) { continue; }
        Light light = lights[id];
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0) { continue; }
        const float fd = light.shadow_fade;
        const bool tested = fd > 0.0 && !local_shadow_faces(light);
        if (!tested && !(UNTESTED && fd < 1.0)) { continue; }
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
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
            if (all(c <= 0.0)) { continue; }
            if (MEDIUM != 0) { c *= medium_t<MEDIUM>(lm, pos, light, id); }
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
            if (mask_visibility(traced, k) > 0.0f) { continue; }
            const uint id = lc.id(k);
            Light light = lights[id];
            light.radius = capped_light_radius(r, id, light.radius);
            float3 l;
            float dist;
            local_light_incident(light, pos, l, dist);
            if (trace_visible(o.get(), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW)) { mask_set(mask, k); }
        }
    }
    if (AREA == 0 || (r.flags & TAU_LIGHT_REFS_AREA) == 0u) { return mask; }
    for (uint k = lc.count; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        if (!light_may_ray(words, id)) { continue; }
        const Light light = lights[id];
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
        const float fd = light.shadow_fade;
        if (!(fd > 0.0 && !local_shadow_faces(light)) && !(UNTESTED && fd < 1.0)) { continue; }
        const float3 to = light.position - pos;
        const float dist = length(to);
        const float3 l = to / max(dist, 1e-4);
        if (trace_visible(o.get(), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW)) { mask_set(mask, k); }
    }
    return mask;
}

// cs_direct_rays_classify: a pixel may take one of direct_light_rays' rays (a superset: the directional light past the
// cascades, or a light of its cell that cs_direct_rays_lights marks)
public bool direct_light_rays_possible(LightRefs r, uint* words, bool untested, bool dir_light, DirLightMaps dm,
                                       float3 pos, float3 ng)
{
    if (dir_light && dir_light_ray_needed(dm, pos, ng)) { return true; }
    if (r.count == 0u || (words[0] == 0u && !(untested && words[1] != 0u))) { return false; }
    const LightCell lc = light_cell(r, pos);
    for (uint k = 0; k < lc.listed; ++k)
    {
        if (light_may_ray(words, lc.id(k))) { return true; }
    }
    return false;
}

// dir_light_visibility / eval_dir_light_in with the mask's bit in the ray's place
float dir_light_visibility_masked(DirLightMaps m, float3 pos, float3 ng, uint2* mask)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_pcf(m, pos, ng, vis)) { return vis; }
    }
    return mask_visibility(mask, TAU_DIRECT_RAYS_DIR_LIGHT_BIT);
}

public float3 eval_dir_light_in_masked<let DENSE : bool>(DirLightMaps m, float3 pos, float3 ng, float3 n, float3 v,
                                                         float3 albedo, float roughness, float metallic, uint2* mask)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, albedo, roughness, metallic);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility_masked(m, pos, ng, mask);
    return vis > 0.0f
               ? dir_light * (vis * (DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos)))
               : 0.0f;
}

// local_light_visibility with the mask's bit k in the ray's place
float local_light_visibility_masked(Light light, float3 pos, float3 ng, uint2* mask, uint k)
{
    float vis;
    if (local_shadow_map(light, pos, ng, vis)) { return vis; }
    return mask_visibility(mask, k);
}

// eval_local_lights with the mask's bits in its rays' place (light_cell: its ALL_SLOTS is never set)
public float3 eval_local_lights_masked<let AREA : int, let MEDIUM : int, let UNTESTED : bool>(
    LightRefs r, float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic, uint2* mask)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);

    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    float3 sum = 0.0, rest = 0.0;
    VisRatio vr = VisRatio();
    UntestedTop top = UntestedTop();
    for (uint k = 0; k < lc.count; ++k)
    {
        const uint id = lc.id(k);
        Light light = lights[id];
        light.radius = capped_light_radius(r, id, light.radius);
        float3 l;
        float dist;
        float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        float fd = light.shadow_fade;
        float lum = luminance(c) * fd;
        float vis = fd > 0.0 ? local_light_visibility_masked(light, pos, ng, mask, k) : 1.0;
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
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
            if (MEDIUM != 0) { c *= medium_t<MEDIUM>(lm, pos, light, id); }
            c *= 1.0 - light.shadow_fade;
            const float vis = mask_visibility(mask, k);
            rest = max(rest - c, 0.0);
            vr.add(luminance(c), vis);
            sum += c * vis;
        }
    }
    const float ratio = vr.ratio();
    sum += rest * ratio;
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        sum += eval_area_lights_masked<MEDIUM, UNTESTED>(r, lc, lm, pos, ng, n, v, albedo, roughness, metallic,
                                                         ratio, mask);
    }
    return sum;
}

// eval_area_lights<VIS_FILTER> over the cell's area lights with the mask's bits in its rays' place
float3 eval_area_lights_masked<let MEDIUM : int, let UNTESTED : bool>(LightRefs r, LightCell lc, LightMedium lm,
                                                                    float3 pos, float3 ng, float3 n, float3 v,
                                                                    float3 albedo, float roughness, float metallic,
                                                                    float ratio, uint2* mask)
{
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    float3 sum = 0.0;
    for (uint k = lc.count; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        float3 c = area_light_shade(light, shapes[id], pos, ng, n, v, albedo, roughness, metallic);
        if (all(c <= 0.0)) { continue; }
        if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            sum += MEDIUM != 0 ? c * medium_t<MEDIUM>(lm, pos, light, id) : c;
            continue;
        }
        const float fd = light.shadow_fade;
        float vis = 1.0;
        if (fd > 0.0) { vis = local_light_visibility_masked(light, pos, ng, mask, k); }
        float untested = ratio;
        if (UNTESTED && fd < 1.0) { untested = mask_visibility(mask, k); }
        const float arrives = vis * fd + (1.0 - fd) * untested;
        if (MEDIUM == 0) { sum += c * arrives; }
        else if (arrives > 0.0) { sum += c * (arrives * medium_t<MEDIUM>(lm, pos, light, id)); }
    }
    return sum;
}

// the GI's secondary shading (the radiance cache): Lambert, and coarse visibility, its samples averaged over many rays,
// cells and frames: one 2x2 gather in the directional light's cascades or a light's atlas face, else a ray

public float dir_light_visibility_coarse(DirLightMaps m, float3 pos, float3 ng)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_coarse(m, pos, ng, vis)) { return vis; }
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

// by the visibility kind VIS (a reflection hit's filter: seen sharp)
float local_light_visibility_lod<let VIS : int>(Light light, float3 pos, float3 ng, DrawnLod lod, float3 l, float dist)
{
    return VIS == VIS_COARSE ? local_light_visibility_coarse(light, pos, ng, l, dist)
           : VIS == VIS_RAYS ? local_light_ray(pos, ng, lod, l, dist)
                             : local_light_visibility(light, pos, ng, lod, l, dist);
}

float local_light_visibility_at<let VIS : int>(Light light, float3 pos, float3 ng, float3 l, float dist)
{ return local_light_visibility_lod<VIS>(light, pos, ng, no_drawn_lod(), l, dist); }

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
    const LightMedium lm = light_medium();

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
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, -1.0f, 0.0f, l, dist);
            if (all(c <= 0.0f)) { continue; }
            if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                sum += c * light_medium_transmittance_dense(lm, pos, light, id);
                continue;
            }
            const float fd = light_tested_share<VIS>(r, light);
            const float lum = luminance(c) * fd;
            const float vis = fd > 0.0f ? local_light_visibility_at<VIS>(light, pos, ng, l, dist) : 1.0f;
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
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, -1.0f, 0.0f, l, dist);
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
            const float3 c = point_light_shade(light, pos, ng, n, v, albedo, -1.0f, 0.0f, l, dist) *
                             light_medium_transmittance_dense(lm, pos, light, id);
            const float fd = light_tested_share<VIS>(r, light);
            const float vis = local_light_visibility_at<VIS>(light, pos, ng, l, dist);
            tested += c * fd;
            vr.add_share(lum, vis, fd);
            sum += c * (vis * fd);
        }
        ratio = vr.ratio();
        result = sum + max(total - tested, 0.0f) * ratio + unshadowed;
    }
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        result += eval_area_lights<VIS, 2, UNTESTED_BUDGET>(r, lc, lm, count, lc.listed, pos, ng, n, v, albedo, -1.0f,
                                                               0.0f, no_drawn_lod(), ratio);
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
float visit_top_lights<let VIS : int, let MEDIUM : int, V : ILightVisitor>(LightRefs r, LightCell lc, float3 pos,
                                                                              float3 ng, float3 n, DrawnLod lod,
                                                                              uint shadow_max, inout V v)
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
        const float vis = local_light_visibility_lod<VIS>(light, pos, ng, lod, l, dist);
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
// no light reaches into the medium); UNTESTED: UNTESTED_RATIO / _RAYS on screen, _BUDGET at hits
public void visit_local_lights<let AREA : int, let VIS : int, let MEDIUM : int, let UNTESTED : int,
                               V : ILightVisitor>(LightRefs r, float3 pos, float3 ng, float3 n, DrawnLod lod,
                                                  uint shadow_max, inout V v)
{
    if (r.count == 0u) { return; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell(r, pos);
    const uint count = lc.count;

    float ratio = 1.0;
    if (shadow_max < count)
    {
        ratio = visit_top_lights<VIS, MEDIUM>(r, lc, pos, ng, n, lod, shadow_max, v);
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
            if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                v.light(s);
                continue;
            }
            const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility_lod<VIS>(light, pos, ng, lod, s.l, s.distance) : 1.0;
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
                const uint id = lc.id(key & TOPK_INDEX_MASK);
                Light light = lights[id];
                float3 l;
                float dist;
                light_towards(light, pos, l, dist);
                const float vis = local_light_ray(pos, ng, lod, l, dist);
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
                    fd > 0.0 ? local_light_visibility_lod<VIS>(light, pos, ng, lod, s.l, s.distance) : 1.0;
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
        if (below) { s.visibility = 0.0; }
        else if ((light.flags & TAU_LIGHT_NO_SHADOW) == 0u)
        {
            const float fd = UNTESTED == UNTESTED_BUDGET ? light_tested_share<VIS>(r, light) : light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility_lod<VIS>(light, pos, ng, lod, l, dist) : 1.0;
            float untested = ratio;
            if (UNTESTED == UNTESTED_RAYS && fd < 1.0) { untested = local_light_ray(pos, ng, lod, l, dist); }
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
