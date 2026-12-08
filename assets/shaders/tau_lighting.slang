// light evaluation: BRDF, the directional light, the local lights and their visibility; raw radiance, the callers apply
// the exposure. The visit_* functions hand the same lights to a shaded class (tau_material.slang ILightContext)
module tau_lighting;

import tau_fog;
import tau_globals;
import tau_ltc;
import tau_material;
import tau_sampling;
import tau_shadow;
import tau_trace;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// Lambert + GGX (height-correlated Smith, Schlick Fresnel); BRDF x cos(theta_l)
public float3 eval_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{
    const float nl = dot(n, l);
    if (nl <= 0.0f) { return 0.0f; }
    const float nv = max(dot(n, v), 1e-4f);
    const float3 h = normalize(v + l);
    const float nh = saturate(dot(n, h));
    const float vh = saturate(dot(v, h));

    const float a = roughness * roughness;
    const float a2 = a * a;
    const float dd = nh * nh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / (PI * dd * dd);
    const float gv = nl * sqrt(nv * nv * (1.0f - a2) + a2);
    const float gl = nv * sqrt(nl * nl * (1.0f - a2) + a2);
    const float vis = 0.5f / max(gv + gl, 1e-5f);
    const float3 f0 = lerp(float3(0.04f), albedo, metallic);
    const float3 f = f0 + (1.0f - f0) * pow(1.0f - vh, 5.0f);

    const float3 diffuse = albedo * (1.0f - metallic) / PI;
    return (diffuse * (1.0f - f) + d * vis * f) * nl;
}

// Lambert only, view independent
public float3 eval_diffuse_cos(float3 n, float3 l, float3 albedo) { return albedo / PI * max(dot(n, l), 0.0f); }

// the GGX lobe's dominant direction (Lagarde & de Rousiers 2014): towards the normal as the roughness grows
public float3 specular_dominant_dir(float3 n, float3 v, float roughness)
{
    const float a = roughness * roughness;
    return normalize(lerp(n, reflect(-v, n), (1.0f - a) * (sqrt(1.0f - a) + a)));
}

// the split sum's environment BRDF: eval_brdf_cos's specular directional albedo (the LTC table's amplitude), x the
// prefiltered light towards the lobe
public float3 env_brdf(float3 n, float3 v, float3 albedo, float roughness, float metallic)
{
    const float2 amp = ltc_amplitude(roughness, saturate(dot(n, v)));
    const float3 f0 = lerp(float3(0.04f), albedo, metallic);
    return f0 * amp.x + (1.0f - f0) * amp.y;
}

// the specular occlusion of an obscurance ao (1: open) (Lagarde & de Rousiers 2014)
public float specular_occlusion(float nv, float ao, float roughness)
{ return saturate(pow(nv + ao, exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao); }

// roughness < 0: Lambert only
public float3 eval_any_brdf_cos(float3 n, float3 v, float3 l, float3 albedo, float roughness, float metallic)
{ return roughness < 0.0f ? eval_diffuse_cos(n, l, albedo) : eval_brdf_cos(n, v, l, albedo, roughness, metallic); }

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

// the cascades' filter, else (or outside them) one ray towards the directional light
public float dir_light_visibility(float3 pos, float3 ng, DrawnLod lod)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_pcf(pos, ng, vis)) { return vis; }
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

// the shadowed directional light through the fog; ng: the geometric normal (ray offset, terminator); DENSE: through
// the dense volumes too (eval_dir_light: always)
public float3 eval_dir_light_in<let DENSE : bool>(float3 pos, float3 ng, float3 n, float3 v, float3 albedo,
                                                  float roughness, float metallic, DrawnLod lod)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, v, albedo, roughness, metallic);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility(pos, ng, lod);
    return vis > 0.0f
               ? dir_light * (vis * (DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos)))
               : 0.0f;
}

public float3 eval_dir_light(float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness, float metallic,
                             DrawnLod lod)
{ return eval_dir_light_in<true>(pos, ng, n, v, albedo, roughness, metallic, lod); }

public uint light_grid_cell(LightRefs r, float3 pos)
{ return world_grid_cell(pos, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS); }

// the lights the grid lists at pos (debug view)
public uint light_grid_listed(LightRefs r, float3 pos)
{ return r.count == 0u ? 0u : world_grid_count((uint*)r.grid, light_grid_cell(r, pos)); }

// unshadowed radiance arriving from one point/spot light, l and dist returned for the shadow ray
public float3 local_light_incident(Light light, float3 pos, out float3 l, out float dist)
{
    float3 to = light.position - pos;
    float d2 = dot(to, to);
    dist = sqrt(d2);
    l = to / max(dist, 1e-4);
    if (dist >= light.range) { return 0.0; }
    float r4 = (d2 * d2) / (light.range * light.range * light.range * light.range);
    float window = saturate(1.0 - r4);
    float atten = window * window / max(d2, 0.01);
    if ((light.flags & TAU_LIGHT_SPOT) != 0)
    {
        float s = saturate(dot(-l, light.direction) * light.spot_scale + light.spot_offset);
        atten *= s * s;
    }
    return light.color * atten;
}

// in a medium (the froxels, particles): local_light_incident with an area light's far field (its projected area seen
// from pos over d^2, the distance held at the light's size)
public float3 local_light_incident_medium(Light light, float3 pos, out float3 l, out float dist)
{
    if ((light.flags & TAU_LIGHT_AREA) == 0u) { return local_light_incident(light, pos, l, dist); }
    const float3 to = light.position - pos;
    const float d2 = dot(to, to);
    dist = sqrt(d2);
    l = to / max(dist, 1e-4f);
    if (dist >= light.range) { return 0.0f; }
    const float r4 = (d2 * d2) / (light.range * light.range * light.range * light.range);
    const float window = saturate(1.0f - r4);
    const float c = dot(light.direction, l);
    const float cosf = (light.flags & TAU_LIGHT_RECT) != 0u ? -c : sqrt(max(1.0f - c * c, 0.0f));
    if (cosf <= 0.0f) { return 0.0f; }
    return light.color * (window * window * cosf / max(d2, max(light.spot_scale * (1.0f / PI), 0.01f)));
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

// the light's atlas faces where it has them, else one ray to its centre
float local_light_visibility(Light light, float3 pos, float3 ng, DrawnLod lod, float3 l, float dist)
{
    float vis;
    // fixed taps until TAA integrates rotated ones
    if (local_shadow_map(light, pos, ng, 0.0f, vis)) { return vis; }
    return trace_visible(offset_ray_origin(pos, ng, lod), l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f
                                                                                                           : 0.0f;
}

// a light's medium where it arrives: MEDIUM 1 the analytic one, 2 the dense volumes too
public float medium_t<let MEDIUM : int>(LightMedium lm, float3 pos, Light light, uint id)
{
    return MEDIUM == 2 ? light_medium_transmittance_dense(lm, pos, light, id)
                       : light_medium_transmittance(lm, pos, light.position, id);
}

// every local light the grid lists at pos, each tested (its atlas faces, else a ray), NO_SHADOW ones as they are.
// shadow_fade < 1 (a light gaining or losing its faces; 0 without them in the atlas's mode) leaves that share untested:
// it is scaled by the tested point/spot lights' contribution-weighted visibility. AREA = 0 compiles the area lights
// out (no slot holds one), MEDIUM = 0 the medium between the lights and pos (no light reaches into one), 2 the dense
// volumes too
public float3 eval_local_lights<let AREA : int, let MEDIUM : int>(LightRefs r, float3 pos, float3 ng, float3 n,
                                                                  float3 v, float3 albedo, float roughness,
                                                                  float metallic, DrawnLod lod)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    // the cell lists its area lights last
    const uint listed = brute ? r.count : world_grid_count(grid, cell);
    const uint count = brute ? listed : listed - min(world_grid_extra(grid, cell), listed);

    // the medium's reads once, MEDIUM = 0: none
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    float3 sum = 0.0, rest = 0.0;
    float vis_lum = 0.0, all_lum = 0.0;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        Light light = lights[id];
        if (brute && light_is_area(light)) { continue; }
        // no sphere overlapping a surface
        light.radius = min(light.radius, 0.9f * ((float*)r.clearance)[id]);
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
        float lum = dot(c, float3(0.2126, 0.7152, 0.0722)) * fd;
        float vis = fd > 0.0 ? local_light_visibility(light, pos, ng, lod, l, dist) : 1.0;
        // through the medium where it arrives (tested and visible, or an untested share)
        if (MEDIUM != 0 && (vis * fd > 0.0 || fd < 1.0))
        {
            c *= medium_t<MEDIUM>(lm, pos, light, id);
        }
        rest += c * (1.0 - fd);
        all_lum += lum;
        vis_lum += lum * vis;
        sum += c * (vis * fd);
    }
    const float ratio = all_lum > 0.0 ? vis_lum / all_lum : 1.0;
    sum += rest * ratio;
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        sum += eval_area_lights<0, MEDIUM>(r, cell, brute, brute ? 0u : count, listed, pos, ng, n, v, albedo, roughness,
                                   metallic, lod, ratio);
    }
    return sum;
}

// the cell's area lights (k in [k0, k1); brute force: every slot, the others skipped), each tested like a point light
// at its centre; ratio: the point/spot lights' visibility for an untested share; COARSE: local_light_visibility_coarse;
// MEDIUM: through the medium
float3 eval_area_lights<let COARSE : int, let MEDIUM : int>(LightRefs r, uint cell, bool brute, uint k0, uint k1,
                                                            float3 pos, float3 ng, float3 n, float3 v, float3 albedo,
                                                            float roughness, float metallic, DrawnLod lod, float ratio)
{
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    uint* grid = (uint*)r.grid;
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    float3 sum = 0.0;
    for (uint k = k0; k < k1; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (brute && !light_is_area(light)) { continue; }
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
        const float fd = light.shadow_fade;
        const float3 l = to / max(dist, 1e-4);
        float vis = 1.0;
        if (fd > 0.0)
        {
            vis = COARSE != 0 ? local_light_visibility_coarse(light, pos, ng, l, dist)
                              : local_light_visibility(light, pos, ng, lod, l, dist);
        }
        const float arrives = vis * fd + (1.0 - fd) * ratio;
        // through the medium from its centre
        if (MEDIUM == 0) { sum += c * arrives; }
        else if (arrives > 0.0) { sum += c * (arrives * medium_t<MEDIUM>(lm, pos, light, id)); }
    }
    return sum;
}

// the GI's secondary shading (the radiance cache): Lambert, and coarse visibility, its samples averaged over many rays,
// cells and frames: one 2x2 gather in the directional light's cascades or a light's atlas face, else a ray

public float dir_light_visibility_coarse(float3 pos, float3 ng)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u)
    {
        float vis;
        if (dir_light_shadow_coarse(pos, ng, vis)) { return vis; }
    }
    return trace_visible(offset_ray_origin(pos, ng), globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f
                                                                                                             : 0.0f;
}

public float3 eval_dir_light_coarse(float3 pos, float3 ng, float3 n, float3 albedo)
{
    const float3 dir_light = eval_dir_light_unshadowed(ng, n, ng, albedo, -1.0f, 0.0f);
    if (all(dir_light <= 0.0f)) { return 0.0f; }
    const float vis = dir_light_visibility_coarse(pos, ng);
    return vis > 0.0f ? dir_light * (vis * fog_dir_light_transmittance_dense(pos)) : 0.0f;
}

// visibility in the medium (the froxels, particles): one 2x2 comparison, no normal offset and no filter (a froxel and
// its history are wider than a texel); beyond the directional light's cascades lit, without cascades one ray
public float dir_light_visibility_volume(float3 pos)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_SHADOWS) == 0u) { return 1.0f; }
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) == 0u)
    {
        return trace_visible(pos, globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
    }
    float4 q;
    const int ci = dir_light_cascade_at(pos, 0.0f, 1.0f / float(globals.dir_light_shadow_res), q);
    if (ci < 0) { return 1.0f; }
    const uint c = uint(ci);
    const DirLightCascade sc = dir_light_cascade(c);
    const float2 uv = q.xy * 0.5f + 0.5f;
    const float4 d = getTexture(globals.dir_light_atlas)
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
    if (globals.light_shadow_atlas == 0u)
    {
        const float dist = length(d0);
        return trace_visible(pos, -d0 / max(dist, 1e-4f), max(dist - 0.01f, 0.0f), TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
    }
    if (light.shadow_tile == TAU_LIGHT_SHADOW_NONE) { return 1.0f; }
    const float3 ad = abs(d0);
    uint face = 0u;
    if (!light_is_spot(light))
    {
        face = ad.x >= ad.y && ad.x >= ad.z ? (d0.x < 0.0f ? 1u : 0u)
               : ad.y >= ad.z               ? (d0.y < 0.0f ? 3u : 2u)
                                            : (d0.z < 0.0f ? 5u : 4u);
    }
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

// COARSE: the GI's one 2x2 gather, else the screen's filter (a reflection hit, seen sharp)
float local_light_visibility_lod<let COARSE : int>(Light light, float3 pos, float3 ng, DrawnLod lod, float3 l,
                                                   float dist)
{
    return COARSE != 0 ? local_light_visibility_coarse(light, pos, ng, l, dist)
                       : local_light_visibility(light, pos, ng, lod, l, dist);
}

float local_light_visibility_at<let COARSE : int>(Light light, float3 pos, float3 ng, float3 l, float dist)
{ return local_light_visibility_lod<COARSE>(light, pos, ng, no_drawn_lod(), l, dist); }

// a top-K entry: the luminance's bits (positive floats sort like them) over the light's list position
static const uint TOPK_INDEX_MASK = 0xFFFu;

// Lambert at a ray hit from every local light the grid lists at pos; with more shadowed lights than shadow_max the
// brightest shadow_max (by unshadowed luminance) are tested and the rest scaled by their contribution-weighted
// visibility, so lights behind walls do not leak in; NO_SHADOW ones as they are, an untested share (shadow_fade < 1)
// like the rest. COARSE: the GI's visibility (the radiance cache), else the screen's (reflection hits)
public float3 eval_local_lights_lambert<let AREA : int, let COARSE : int>(LightRefs r, float3 pos, float3 ng, float3 n,
                                                                         float3 albedo, uint shadow_max)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    const uint listed = brute ? r.count : world_grid_count(grid, cell);
    const uint count = brute ? listed : listed - min(world_grid_extra(grid, cell), listed);
    // Lambert: no view direction
    const float3 v = ng;
    const LightMedium lm = light_medium();

    float3 result;
    float ratio;
    if (shadow_max >= count)
    {
        float3 sum = 0.0f, rest = 0.0f;
        float vis_lum = 0.0f, all_lum = 0.0f;
        for (uint k = 0; k < count; ++k)
        {
            const uint id = brute ? k : world_grid_id(grid, cell, k);
            const Light light = lights[id];
            if (brute && light_is_area(light)) { continue; }
            float3 l;
            float dist;
            float3 c = point_light_shade(light, pos, ng, n, v, albedo, -1.0f, 0.0f, l, dist);
            if (all(c <= 0.0f)) { continue; }
            if ((light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                sum += c * light_medium_transmittance_dense(lm, pos, light, id);
                continue;
            }
            const float fd = light.shadow_fade;
            const float lum = luminance(c) * fd;
            const float vis = fd > 0.0f ? local_light_visibility_at<COARSE>(light, pos, ng, l, dist) : 1.0f;
            // through the medium where it arrives
            if (vis * fd > 0.0f || fd < 1.0f) { c *= light_medium_transmittance_dense(lm, pos, light, id); }
            rest += c * (1.0f - fd);
            all_lum += lum;
            vis_lum += lum * vis;
            sum += c * (vis * fd);
        }
        ratio = all_lum > 0.0f ? vis_lum / all_lum : 1.0f;
        result = sum + rest * ratio;
    }
    else
    {
        // pass 1: every light's unshadowed contribution summed, the brightest K testable ones kept (insertion into a
        // short sorted list); pass 2 re-evaluates those K with their test: N + K evaluations
        const uint k_max = min(shadow_max, TAU_GI_SHADOW_TOPK);
        uint top[TAU_GI_SHADOW_TOPK];
        uint n_top = 0u;
        float3 total = 0.0f, unshadowed = 0.0f;
        for (uint k = 0; k < count; ++k)
        {
            const uint id = brute ? k : world_grid_id(grid, cell, k);
            const Light light = lights[id];
            if (brute && light_is_area(light)) { continue; }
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
            if (k_max == 0u || !(light.shadow_fade > 0.0f)) { continue; }
            const float lum = luminance(c);
            if (!(lum > 0.0f)) { continue; }
            const uint key = (asuint(lum) & ~TOPK_INDEX_MASK) | (k & TOPK_INDEX_MASK);
            if (n_top == k_max && key <= top[n_top - 1u]) { continue; }
            uint j = n_top < k_max ? n_top++ : n_top - 1u;
            for (; j > 0u && top[j - 1u] < key; --j) { top[j] = top[j - 1u]; }
            top[j] = key;
        }

        float3 sum = 0.0f, tested = 0.0f;
        float vis_lum = 0.0f, all_lum = 0.0f;
        for (uint j = 0; j < n_top; ++j)
        {
            const uint k = top[j] & TOPK_INDEX_MASK;
            const float lum = asfloat(top[j] & ~TOPK_INDEX_MASK);
            const uint id = brute ? k : world_grid_id(grid, cell, k);
            const Light light = lights[id];
            float3 l;
            float dist;
            const float3 c = point_light_shade(light, pos, ng, n, v, albedo, -1.0f, 0.0f, l, dist) *
                             light_medium_transmittance_dense(lm, pos, light, id);
            const float fd = light.shadow_fade;
            const float vis = local_light_visibility_at<COARSE>(light, pos, ng, l, dist);
            tested += c * fd;
            all_lum += lum * fd;
            vis_lum += lum * vis * fd;
            sum += c * (vis * fd);
        }
        ratio = all_lum > 0.0f ? vis_lum / all_lum : 1.0f;
        result = sum + max(total - tested, 0.0f) * ratio + unshadowed;
    }
    if (AREA != 0 && (r.flags & TAU_LIGHT_REFS_AREA) != 0u)
    {
        result += eval_area_lights<COARSE, 2>(r, cell, brute, brute ? 0u : count, listed, pos, ng, n, v, albedo, -1.0f,
                                           0.0f, no_drawn_lod(), ratio);
    }
    return result;
}

// the path tracer's local lights: every light the grid lists at pos traced to a point on it (a point / spot light's
// sphere through the cone it subtends, an area light's quad uniformly), NO_SHADOW ones too, every opaque surface
// blocking; xi turned per light
public float3 trace_local_lights(LightRefs r, float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness,
                                 float metallic, float2 xi)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    const uint listed = brute ? r.count : world_grid_count(grid, cell);
    const uint count = brute ? listed : listed - min(world_grid_extra(grid, cell), listed);
    const float3 origin = offset_ray_origin(pos, ng);

    float3 sum = 0.0f;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        Light light = lights[id];
        if (brute && light_is_area(light)) { continue; }
        light.radius = min(light.radius, 0.9f * ((float*)r.clearance)[id]);
        float3 l;
        float dist;
        const float3 c = point_light_shade(light, pos, ng, n, v, albedo, roughness, metallic, l, dist);
        if (all(c <= 0.0f)) { continue; }
        if (light.radius > 0.0f)
        {
            sample_sphere_light(origin, light.position, light.radius,
                                frac(xi + float2(float(k) * 0.618034f, float(k) * 0.754878f)), l, dist);
        }
        if (trace_visible(origin, l, max(dist - 0.01f, 0.0f), TAU_RAY_MASK_OPAQUE)) { sum += c; }
    }
    if ((r.flags & TAU_LIGHT_REFS_AREA) == 0u) { return sum; }

    for (uint k = brute ? 0u : count; k < listed; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (brute && !light_is_area(light)) { continue; }
        float3 dir;
        float dl;
        const float3 w = area_light_sample(light, shapes[id], pos,
                                           frac(xi + float2(float(k) * 0.618034f, float(k) * 0.754878f)), dir, dl);
        if (all(w <= 0.0f) || dot(ng, dir) <= 0.0f) { continue; }
        const float3 c = eval_any_brdf_cos(n, v, dir, albedo, roughness, metallic) * w;
        if (any(c > 0.0f) && trace_visible(origin, dir, max(dl - 0.01f, 0.0f), TAU_RAY_MASK_OPAQUE)) { sum += c; }
    }
    return sum;
}

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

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

// a point / spot light of the grid through the medium, unshadowed (visibility 0 below the geometric surface); false:
// out of reach or an area light
bool point_light_sample(LightRefs r, uint id, float3 pos, float3 ng, out Light light, out LightSample s)
{
    light = ((Light*)r.lights)[id];
    // no sphere overlapping a surface
    light.radius = min(light.radius, 0.9f * ((float*)r.clearance)[id]);
    float3 l = 0.0;
    float dist = 0.0;
    float3 li = light_is_area(light) ? float3(0.0) : local_light_incident(light, pos, l, dist);
    if (any(li > 0.0)) { li *= fog_light_transmittance(pos, light, id); }
    s = light_sample(l, li, dist, light.radius,
                     (light.flags & TAU_LIGHT_SPOT) != 0u ? LIGHT_KIND_SPOT : LIGHT_KIND_POINT, false);
    if (dot(ng, l) <= 0.0) { s.visibility = 0.0; }
    return any(li > 0.0);
}

// a ray hit's point / spot lights with more shadowed lights than shadow_max: the brightest shadow_max (unshadowed,
// Lambert weighted) tested, the rest at their visibility ratio (eval_local_lights_lambert's split); NO_SHADOW and
// below-surface ones as they are. Returns the ratio
float visit_top_lights<let COARSE : int, V : ILightVisitor>(LightRefs r, bool brute, uint cell, uint count, float3 pos,
                                                            float3 ng, float3 n, DrawnLod lod, uint shadow_max,
                                                            inout V v)
{
    uint* grid = (uint*)r.grid;
    const uint k_max = min(shadow_max, TAU_GI_SHADOW_TOPK);
    uint top[TAU_GI_SHADOW_TOPK] = {};
    uint n_top = 0u;
    for (uint k = 0; k < count; ++k)
    {
        Light light;
        LightSample s;
        if (!point_light_sample(r, brute ? k : world_grid_id(grid, cell, k), pos, ng, light, s)) { continue; }
        if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
        {
            v.light(s);
            continue;
        }
        if (k_max == 0u || !(light.shadow_fade > 0.0)) { continue; }
        const float lum = dot(s.illuminance, LUMA) * saturate(dot(n, s.l));
        if (!(lum > 0.0)) { continue; }
        const uint key = (asuint(lum) & ~TOPK_INDEX_MASK) | (k & TOPK_INDEX_MASK);
        if (n_top == k_max && key <= top[n_top - 1u]) { continue; }
        uint j = n_top < k_max ? n_top++ : n_top - 1u;
        for (; j > 0u && top[j - 1u] < key; --j) { top[j] = top[j - 1u]; }
        top[j] = key;
    }

    float top_vis[TAU_GI_SHADOW_TOPK];
    float vis_lum = 0.0, all_lum = 0.0;
    for (uint j = 0; j < n_top; ++j)
    {
        const uint k = top[j] & TOPK_INDEX_MASK;
        const float lum = asfloat(top[j] & ~TOPK_INDEX_MASK);
        Light light;
        LightSample s;
        point_light_sample(r, brute ? k : world_grid_id(grid, cell, k), pos, ng, light, s);
        const float fd = light.shadow_fade;
        top_vis[j] = local_light_visibility_lod<COARSE>(light, pos, ng, lod, s.l, s.distance);
        all_lum += lum * fd;
        vis_lum += lum * top_vis[j] * fd;
    }
    const float ratio = all_lum > 0.0 ? vis_lum / all_lum : 1.0;

    for (uint k = 0; k < count; ++k)
    {
        Light light;
        LightSample s;
        if (!point_light_sample(r, brute ? k : world_grid_id(grid, cell, k), pos, ng, light, s)) { continue; }
        if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
        s.visibility = ratio;
        for (uint j = 0; j < n_top; ++j)
        {
            if ((top[j] & TOPK_INDEX_MASK) != k) { continue; }
            const float fd = light.shadow_fade;
            s.visibility = top_vis[j] * fd + (1.0 - fd) * ratio;
        }
        v.light(s);
    }
    return ratio;
}

// eval_local_lights' lights and visibility for a shaded class. A light's untested share (fading, or without atlas
// tiles) takes the tested lights' visibility ratio, weighted by Lambert here (the class's response is unknown): those
// lights wait for a second loop, the area lights come last. shadow_max: the shadowed point / spot lights tested (~0u
// on screen: all), COARSE: the GI's visibility (the radiance cache), else the screen's filter
public void visit_local_lights<let AREA : int, let COARSE : int, V : ILightVisitor>(LightRefs r, float3 pos, float3 ng,
                                                                                   float3 n, DrawnLod lod,
                                                                                   uint shadow_max, inout V v)
{
    if (r.count == 0u) { return; }
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    const uint listed = brute ? r.count : world_grid_count(grid, cell);
    const uint count = brute ? listed : listed - min(world_grid_extra(grid, cell), listed);

    float ratio = 1.0;
    if (shadow_max < count)
    {
        ratio = visit_top_lights<COARSE>(r, brute, cell, count, pos, ng, n, lod, shadow_max, v);
    }
    else
    {
        float vis_lum = 0.0, all_lum = 0.0;
        bool deferred = false;
        for (uint k = 0; k < count; ++k)
        {
            const uint id = brute ? k : world_grid_id(grid, cell, k);
            Light light;
            LightSample s;
            if (!point_light_sample(r, id, pos, ng, light, s)) { continue; }
            if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u)
            {
                v.light(s);
                continue;
            }
            const float fd = light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility_lod<COARSE>(light, pos, ng, lod, s.l, s.distance) : 1.0;
            const float lum = dot(s.illuminance, LUMA) * saturate(dot(n, s.l)) * fd;
            all_lum += lum;
            vis_lum += lum * vis;
            if (fd >= 1.0)
            {
                s.visibility = vis;
                v.light(s);
            }
            else
            {
                deferred = true;
            }
        }
        ratio = all_lum > 0.0 ? vis_lum / all_lum : 1.0;
        if (deferred)
        {
            for (uint k = 0; k < count; ++k)
            {
                const uint id = brute ? k : world_grid_id(grid, cell, k);
                Light light;
                LightSample s;
                if (!point_light_sample(r, id, pos, ng, light, s)) { continue; }
                const float fd = light.shadow_fade;
                if (s.visibility <= 0.0 || (light.flags & TAU_LIGHT_NO_SHADOW) != 0u || fd >= 1.0) { continue; }
                const float vis =
                    fd > 0.0 ? local_light_visibility_lod<COARSE>(light, pos, ng, lod, s.l, s.distance) : 1.0;
                s.visibility = vis * fd + (1.0 - fd) * ratio;
                v.light(s);
            }
        }
    }
    if (AREA == 0 || (r.flags & TAU_LIGHT_REFS_AREA) == 0u) { return; }

    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    for (uint k = brute ? 0u : count; k < listed; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (brute && !light_is_area(light)) { continue; }
        float3 l, li;
        float dist;
        bool below;
        if (!area_light_facing(light, shapes[id], pos, ng, l, dist, li, below)) { continue; }
        li *= fog_light_transmittance(pos, light, id);
        // the disc of the same area (spot_scale holds an area light's area)
        LightSample s = light_sample(l, li, dist, sqrt(light.spot_scale / 3.14159265), LIGHT_KIND_AREA,
                                     (light.flags & TAU_LIGHT_DIFFUSE_ONLY) != 0u);
        if (below) { s.visibility = 0.0; }
        else if ((light.flags & TAU_LIGHT_NO_SHADOW) == 0u)
        {
            const float fd = light.shadow_fade;
            const float vis = fd > 0.0 ? local_light_visibility_lod<COARSE>(light, pos, ng, lod, l, dist) : 1.0;
            s.visibility = vis * fd + (1.0 - fd) * ratio;
        }
        v.light(s);
    }
}
