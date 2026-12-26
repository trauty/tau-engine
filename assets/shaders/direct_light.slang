// the lit HDR from the G-buffer: directional light, point/spot/area lights, emission and the ambient (the screen GI,
// the raw gather's under its view, the probes' irradiance without the screen GI, the sky x ambient_scale without GI),
// pre-exposed; ray shadows leave the drawn level.
// cs_direct_shade<C> lights a shaded class's pixels (albedo_shaded) with its shade() instead, over the resolve's tile
// lists; the plain entries leave them alone (skip_shaded)
import tau_brdf;
import tau_globals;
import tau_view;
import tau_gbuffer;
import tau_gi_screen;
import tau_irradiance;
import tau_lighting;
import tau_lights;
import tau_refl_probes;
import tau_sampling;
import tau_screen_ambient;
import tau_sky;
import tau_classes;
import tau_fog;
import tau_regions;
import tau_shadow;
import tau_vis_surface;

#include "tau/rhi/shader_shared.h"

static const uint CONTACT_STEPS = 12;
// a depth-buffer surface in front of the ray by more than this is not an occluder (m)
static const float CONTACT_THICKNESS = 0.03f;

// a short march towards the directional light through the depth buffer, for the contact the cascades' normal offset and
// resolution lose; 0: occluded. REGIONS: pos and ng the world's, marched in the view's frame (the depth's); another
// region's pixels are not occluders
float contact_shadow<let REGIONS : bool>(uint depth_id, float3 pos, float3 ng, RegionFrame f)
{
    float3 light = 0.0f;
    if (REGIONS)
    {
        pos = f.view_point(pos);
        ng = f.view_dir(ng);
        light = f.view_dir(globals.dir_light_direction.xyz);
    }
    const float3 o = pos + ng * 0.02f;
    for (uint i = 0; i < CONTACT_STEPS; i++)
    {
        const float3 q = o + (REGIONS ? light : globals.dir_light_direction.xyz) *
                                 (globals.dir_light_contact_len * float(i) / float(CONTACT_STEPS));
        const float4 clip = mul(globals.view_proj, float4(q, 1.0f));
        if (clip.w <= 1e-4f) { return 1.0f; }
        const float3 ndc = clip.xyz / clip.w;
        const float2 uv = ndc.xy * 0.5f + 0.5f;
        if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return 1.0f; }
        const int2 tap = int2(uv * float2(globals.render_size));
        const float d = getTexture(depth_id).Load(int3(tap, 0)).r;
        // reverse z: d > ndc.z is a surface in front of q, 1 - ndc.z / d its relative distance to q
        if (d > ndc.z * 1.0001f && (1.0f - ndc.z / d) * clip.w < CONTACT_THICKNESS)
        {
            if (REGIONS && pixel_region(uint2(tap)) != f.region) { continue; }
            return 0.0f;
        }
    }
    return 1.0f;
}

// the pixel's drawn level: its rays leave from past that level's error
DrawnLod pixel_lod(DirectLightParams p, uint2 px)
{ return drawn_lod(p.clusters, p.vis != TAU_BINDLESS_NONE ? getStorageImageUint(p.vis)[px] : TAU_VIS_NONE); }

// the traced reflections at the pixel (raw radiance) and their weight: 1 below the threshold's top `fade`, fading to 0
// at it; 0 without them
float4 traced_reflection(DirectLightParams p, uint2 px, float roughness)
{
    if (p.refl == TAU_BINDLESS_NONE || roughness >= globals.refl_rough_max) { return 0.0f; }
    const float4 r = getStorageImage(p.refl)[px];
    if (!(r.a > 0.0f)) { return 0.0f; }
    const float w =
        saturate((globals.refl_rough_max - roughness) / max(globals.refl_fade * globals.refl_rough_max, 1e-4f));
    return float4(r.rgb / max(globals.exposure, 1e-30f), w);
}

// the traced reflections at the pixel (raw radiance) and their weight; 0 without them
float4 traced_reflection(DirectLightParams p, uint2 px, float roughness, float metallic)
{
    const float w = traced_weight(roughness, metallic);
    if (p.refl == TAU_BINDLESS_NONE || w <= 0.0f) { return 0.0f; }
    const float4 r = getStorageImage(p.refl)[px];
    if (!(r.a > 0.0f)) { return 0.0f; }
    return float4(r.rgb / max(globals.exposure, 1e-30f), w);
}

// the engine's model: the directional light (filtered visibility or the cascades / a ray, contact shadows), the local
// lights and the ambient: the screen GI (the diffuse's light x the directional occlusion's factor, x the spec ratio the
// specular's under the specular occlusion), the raw gather under its view (its light for both), else the probes; raw
// radiance
float3 standard_radiance<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    DirectLightParams p, uint2 px, float3 pos, float3 ng, float3 n, float3 v, float3 albedo, float roughness,
    float metallic, RegionFrame f, DirLightMaps dm)
{
    const DrawnLod lod = pixel_lod(p, px);
    float3 radiance;
    if (p.dir_light_vis != TAU_BINDLESS_NONE)
    {
        const float sv = getStorageImage(p.dir_light_vis)[px].x;
        const float vis = sv >= 0.0f ? sv : 1.0f;
        // the fog's chords only where the directional light arrives
        radiance = 0.0f;
        if (vis > 0.0f)
        {
            radiance = eval_dir_light_unshadowed(ng, n, v, albedo, roughness, metallic) * vis *
                       (DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos));
        }
    }
    else
    {
        radiance = eval_dir_light_in<DENSE>(dm, pos, ng, n, v, albedo, roughness, metallic, lod);
    }
    const bool maps = (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u;
    if (maps && globals.dir_light_contact_len > 0.0f && any(radiance > 0.0f))
    {
        radiance *= contact_shadow<REGIONS>(p.depth, pos, ng, f);
    }
    radiance += eval_local_lights<AREA, MEDIUM, UNTESTED>(pixel_lights<REGIONS>(p, f), pos, ng, n, v, albedo, roughness,
                                                          metallic, lod);
    const float3 kd = ambient_diffuse_weight(albedo, albedo, metallic);
    float3 diffuse, env;
    ambient_light<REGIONS>(p.ambient, p.depth, px, pos, REGIONS ? f.view_dir(ng) : ng, n, v, roughness,
                           REGIONS ? f.region : 0u, diffuse, env);
    // the traced reflections in its place below their threshold (they see their own occluders: no specular occlusion)
    const float4 refl = traced_reflection(p, px, roughness);
    return radiance + kd * diffuse + lerp(env, refl.rgb, refl.a) * env_brdf(n, v, albedo, roughness, metallic);
}

// the filter passes' visibility at the pixel (their -1, no light reaches the surface: 0)
float filtered_visibility(DirectLightParams p, uint2 px) { return max(getStorageImage(p.dir_light_vis)[px].x, 0.0f); }

float3 filtered_dir_light<let DENSE : bool>(DirectLightParams p, uint2 px, float3 pos, float3 ng, float3 n, float3 v,
                                            SurfaceBrdf b)
{
    const float vis = filtered_visibility(p, px);
    // the fog's chords only where the directional light arrives
    return vis > 0.0f ? eval_dir_light_unshadowed(ng, n, v, b) * vis * dir_light_medium_t<DENSE>(pos) : 0.0f;
}

// the engine's model: the direct light's radiance and the ambient: the screen GI (the diffuse's light x the directional
// occlusion's factor, x the spec ratio the specular's under the specular occlusion), the raw gather under its view (its
// light for both), else the probes; raw radiance
float3 with_ambient<let REGIONS : bool>(DirectLightParams p, uint2 px, float3 pos, float3 ng, float3 n, float3 v,
                                        SurfaceBrdf b, RegionFrame f, float3 radiance)
{
    const float3 kd = ambient_diffuse_weight(b.albedo, b);
    float3 diffuse, env;
    ambient_light<REGIONS>(p.ambient, p.depth, px, pos, REGIONS ? f.view_dir(ng) : ng, n, v, b.roughness,
                           REGIONS ? f.region : 0u, diffuse, env);
    // the traced reflections in its place below their threshold (they see their own occluders: no specular occlusion)
    const float4 refl = traced_reflection(p, px, b.roughness, b.metallic);
    return radiance + kd * diffuse + lerp(env, refl.rgb, refl.a) * env_brdf(b);
}

// a G-buffer pixel with something drawn
struct Pixel
{
    float3 pos;
    // unit, towards the camera
    float3 v;
    float3 n;
    float3 ng;
    float3 albedo;
    // roughness, metallic
    float2 mat;
    // pre-exposed
    float3 emission;
};

// depth > 0: something drawn. REGIONS: a region pixel's position and directions carried to the world (f)
Pixel load_pixel<let REGIONS : bool>(DirectLightParams p, uint2 px, float depth, out RegionFrame f)
{
    Pixel o;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 rel = world_rel(uv, depth);
    o.pos = globals.camera_pos.xyz + rel;
    o.v = normalize(-rel);
    const float4 nrm = getStorageImage(p.normal)[px];
    o.n = oct_decode(nrm.xy);
    o.ng = oct_decode(nrm.zw);
    o.albedo = getTexture(p.albedo).Load(int3(px, 0)).rgb;
    o.mat = getStorageImage(p.material)[px].rg;
    o.emission = getStorageImage(p.emissive)[px].rgb;
    f = region_frame(px);
    if (REGIONS)
    {
        o.pos = f.point(o.pos);
        o.v = f.dir(o.v);
        o.n = f.dir(o.n);
        o.ng = f.dir(o.ng);
    }
    return o;
}

// the directional light's cascades a pixel reads: REGIONS a region pixel's (region_dir_light_maps)
DirLightMaps pixel_maps<let REGIONS : bool>(RegionFrame f)
{ return REGIONS ? region_dir_light_maps(f.region) : dir_light_maps(); }

// the light grid a pixel reads: REGIONS a region pixel's own where it has one (region_lights)
LightRefs pixel_lights<let REGIONS : bool>(DirectLightParams p, RegionFrame f)
{ return REGIONS ? region_lights(p.lights, f.region) : p.lights; }

// the reflection probes a pixel reads: REGIONS a region pixel's own grid where it has one (region_refl_probes)
uint64_t pixel_probes<let REGIONS : bool>(RegionFrame f)
{ return REGIONS ? region_refl_probes(f.region) : globals.refl_probes; }

// what the view sees through the pixel with nothing in front; a region pixel's sky turned through its links
float3 pixel_sky<let REGIONS : bool>(uint2 px)
{
    if (!REGIONS) { return sky_background(px); }
    const RegionFrame f = region_frame(px);
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float4 a = unproject_rel(uv, 1.0f);
    const float4 b = unproject_rel(uv + float2(globals.inv_render_size.x, 0.0f), 1.0f);
    const float3 dir = normalize(a.xyz / a.w);
    return sky_radiance(f.dir(dir), length(normalize(b.xyz / b.w) - dir));
}

// AREA = 0: no slot holds an area light, the LTC code compiled out; MEDIUM = 0: no light reaches into the medium, its
// transmittance compiled out, 2: the dense volumes too; DENSE: the scene holds dense volumes (the directional light
// through them); UNTESTED: the brightest untested lights a ray each (UNTESTED_RAYS)
void direct_light<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(uint3 tid)
{
    if (TAU_SOFTWARE_RAYS)
    {
        direct_light_masked<AREA, MEDIUM, DENSE, UNTESTED, REGIONS>(tid);
        return;
    }
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (depth <= 0.0f)
    {
        out_hdr[tid.xy] = float4(pixel_sky<REGIONS>(tid.xy) * globals.exposure, 1.0f);
        return;
    }
    // a shaded class's pixel (the sky's albedo alpha is 0 too)
    if (p.skip_shaded != 0u && albedo_shaded(getTexture(p.albedo).Load(int3(tid.xy, 0)).a)) { return; }
    RegionFrame f;
    const Pixel px = load_pixel<REGIONS>(p, tid.xy, depth, f);
    const float3 radiance = standard_radiance<AREA, MEDIUM, DENSE, UNTESTED, REGIONS>(
        p, tid.xy, px.pos, px.ng, px.n, px.v, px.albedo, px.mat.x, px.mat.y, f, pixel_maps<REGIONS>(f));
    out_hdr[tid.xy] = float4(radiance * globals.exposure + px.emission, 1.0f);
}

// compat: a pixel's shadow rays (cs_direct_rays) at pc.material_buffer
uint2* ray_mask(uint2 px) { return (uint2*)pc.material_buffer + (px.y * globals.render_size.x + px.x); }

// compat: after the masks cs_direct_rays_lights' words: [0] some slot has a tested share without faces, [1] some an
// untested share, then a bit per slot having either
uint* ray_light_words() { return (uint*)((uint2*)pc.material_buffer + globals.render_size.x * globals.render_size.y); }

// compat: after the words the pixels cs_direct_rays traces at: [0] their count, [1..3] its dispatch, then x | y << 16
uint* ray_list(uint light_count) { return ray_light_words() + 2u + (light_count + 31u) / 32u; }

// compat: standard_radiance with the mask's bits in its rays' place; change both
float3 standard_radiance_masked<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool,
                                let REGIONS : bool>(DirectLightParams p, uint2 px, float3 pos, float3 ng, float3 n,
                                                    float3 v, float3 albedo, float roughness, float metallic,
                                                    uint2* mask, RegionFrame f, DirLightMaps dm)
{
    float3 radiance;
    if (p.dir_light_vis != TAU_BINDLESS_NONE)
    {
        const float sv = getStorageImage(p.dir_light_vis)[px].x;
        const float vis = sv >= 0.0f ? sv : 1.0f;
        // the fog's chords only where the directional light arrives
        radiance = 0.0f;
        if (vis > 0.0f)
        {
            radiance = eval_dir_light_unshadowed(ng, n, v, albedo, roughness, metallic) * vis *
                       (DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos));
        }
    }
    else
    {
        radiance = eval_dir_light_in_masked<DENSE>(dm, pos, ng, n, v, albedo, roughness, metallic, mask);
    }
    const bool maps = (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u;
    if (maps && globals.dir_light_contact_len > 0.0f && any(radiance > 0.0f))
    {
        radiance *= contact_shadow<REGIONS>(p.depth, pos, ng, f);
    }
    radiance += eval_local_lights_masked<AREA, MEDIUM, UNTESTED>(pixel_lights<REGIONS>(p, f), pos, ng, n, v, albedo,
                                                                 roughness, metallic, mask);
    const float3 kd = ambient_diffuse_weight(albedo, albedo, metallic);
    float3 diffuse, env;
    ambient_light<REGIONS>(p.ambient, p.depth, px, pos, REGIONS ? f.view_dir(ng) : ng, n, v, roughness,
                           REGIONS ? f.region : 0u, diffuse, env);
    const float4 refl = traced_reflection(p, px, roughness);
    return radiance + kd * diffuse + lerp(env, refl.rgb, refl.a) * env_brdf(n, v, albedo, roughness, metallic);
}

// compat: direct_light with cs_direct_rays' mask, no rays; change both
void direct_light_masked<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    uint3 tid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (depth <= 0.0f)
    {
        out_hdr[tid.xy] = float4(pixel_sky<REGIONS>(tid.xy) * globals.exposure, 1.0f);
        return;
    }
    if (p.skip_shaded != 0u && albedo_shaded(getTexture(p.albedo).Load(int3(tid.xy, 0)).a)) { return; }
    RegionFrame f;
    const Pixel px = load_pixel<REGIONS>(p, tid.xy, depth, f);
    const float3 radiance = standard_radiance_masked<AREA, MEDIUM, DENSE, UNTESTED, REGIONS>(
        p, tid.xy, px.pos, px.ng, px.n, px.v, px.albedo, px.mat.x, px.mat.y, ray_mask(tid.xy), f,
        pixel_maps<REGIONS>(f));
    out_hdr[tid.xy] = float4(radiance * globals.exposure + px.emission, 1.0f);
}

// switches: AREA some slot holds an area light, MEDIUM some light reaches into the medium, DENSE the scene holds
// dense volumes, UNTESTED a shadowed light around the view has an untested share, REGIONS the view has regions
// (regions.h)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light<let AREA : bool, let MEDIUM : bool, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    uint3 tid: SV_DispatchThreadID)
{ direct_light<AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, UNTESTED, REGIONS>(tid); }

// compat: the shadow rays cs_direct_light takes at the pixels cs_direct_rays_classify listed, into their masks (the
// shaded classes' pixels trace their own: a class may ask for the engine's model with its own sample)
void direct_rays<let AREA : int, let MEDIUM : int, let UNTESTED : bool, let REGIONS : bool>(uint3 tid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    uint* list = ray_list(p.lights.count);
    if (tid.x >= list[0]) { return; }
    const uint e = list[4u + tid.x];
    const uint2 xy = uint2(e & 0xFFFFu, e >> 16);
    RegionFrame f;
    const float depth = getTexture(p.depth).Load(int3(xy, 0)).r;
    const Pixel px = load_pixel<REGIONS>(p, xy, depth, f);
    *ray_mask(xy) = direct_light_rays<AREA, MEDIUM, UNTESTED>(
        pixel_lights<REGIONS>(p, f), ray_light_words(), p.dir_light_vis == TAU_BINDLESS_NONE, pixel_maps<REGIONS>(f),
        px.pos, px.ng, px.n, px.v, px.albedo, px.mat.x, px.mat.y, pixel_lod(p, xy));
}

groupshared uint g_ray_kinds;

// compat: ahead of cs_direct_rays, one group over every light slot: ray_light_words
[shader("compute")]
[SoftwareRaysOnly]
[numthreads(256, 1, 1)]
void cs_direct_rays_lights(uint3 tid: SV_GroupThreadID)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    uint* words = ray_light_words();
    if (tid.x == 0u) { g_ray_kinds = 0u; }
    GroupMemoryBarrierWithGroupSync();
    Light* lights = (Light*)p.lights.lights;
    uint kinds = 0u;
    for (uint w = tid.x; w * 32u < p.lights.count; w += 256u)
    {
        uint bits = 0u;
        for (uint j = 0u; j < 32u && w * 32u + j < p.lights.count; ++j)
        {
            const uint k = light_ray_kinds(lights[w * 32u + j]);
            kinds |= k;
            bits |= k != 0u ? 1u << j : 0u;
        }
        words[2u + w] = bits;
    }
    InterlockedOr(g_ray_kinds, kinds);
    GroupMemoryBarrierWithGroupSync();
    if (tid.x == 0u)
    {
        words[0] = g_ray_kinds & 1u;
        words[1] = (g_ray_kinds >> 1) & 1u;
        uint* list = ray_list(p.lights.count);
        list[0] = 0u;
        list[1] = 0u;
        list[2] = 1u;
        list[3] = 1u;
    }
}

// compat: after cs_direct_rays_lights, the pixels cs_direct_light lights that may take a ray into ray_list, a wave's
// at once; pc.custom_data 1: the untested shares take rays (the untested switch)
[shader("compute")]
[SoftwareRaysOnly]
[numthreads(8, 8, 1)]
void cs_direct_rays_classify<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    bool listed = false;
    if (all(tid.xy < globals.render_size))
    {
        const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
        if (depth > 0.0f && !(p.skip_shaded != 0u && albedo_shaded(getTexture(p.albedo).Load(int3(tid.xy, 0)).a)))
        {
            RegionFrame f;
            const Pixel px = load_pixel<REGIONS>(p, tid.xy, depth, f);
            listed = direct_light_rays_possible(pixel_lights<REGIONS>(p, f), ray_light_words(), pc.custom_data != 0u,
                                                p.dir_light_vis == TAU_BINDLESS_NONE, pixel_maps<REGIONS>(f),
                                                px.pos, px.ng);
        }
    }
    const uint n = WaveActiveCountBits(listed);
    if (n == 0u) { return; }
    uint* list = ray_list(p.lights.count);
    uint base = 0u;
    if (WaveIsFirstLane())
    {
        InterlockedAdd(list[0], n, base);
        InterlockedMax(list[1], (base + n + 63u) / 64u);
    }
    base = WaveReadLaneFirst(base);
    if (listed) { list[4u + base + WavePrefixCountBits(listed)] = tid.x | (tid.y << 16); }
}

// switches: cs_direct_light's; dispatched by ray_list
[shader("compute")]
[SoftwareRaysOnly]
[numthreads(64, 1, 1)]
void cs_direct_rays<let AREA : bool, let MEDIUM : bool, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    uint3 tid: SV_DispatchThreadID)
{ direct_rays<AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, UNTESTED, REGIONS>(tid); }

// the light at a screen pixel for a shaded class: the same lights, shadows and ambient as the engine's model
struct ScreenLight<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>
    : ILightContext
{
    DirectLightParams p;
    uint2 px;
    float3 pos;
    float3 ng;
    // the G-buffer's shading normal (the ratio's Lambert weight)
    float3 n;
    float3 v;
    DrawnLod lod;
    // REGIONS: the pixel's region (the screen's lookups in the view's frame)
    RegionFrame f;
    // the directional light's cascades it reads
    DirLightMaps dm;

    // the geometric normal as the screen holds it
    float3 screen_ng() { return REGIONS ? f.view_dir(ng) : ng; }

    void each_light<V : ILightVisitor>(inout V visitor)
    {
        LightSample s;
        if (dir_light_sample(ng, s))
        {
            if (s.visibility > 0.0f && any(s.illuminance > 0.0f))
            {
                if (p.dir_light_vis != TAU_BINDLESS_NONE)
                {
                    const float sv = getStorageImage(p.dir_light_vis)[px].x;
                    s.visibility = sv >= 0.0f ? sv : 1.0f;
                }
                else
                {
                    s.visibility = dir_light_visibility(dm, pos, ng, lod);
                }
                const bool maps = (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u;
                if (maps && globals.dir_light_contact_len > 0.0f && s.visibility > 0.0f)
                {
                    s.visibility *= contact_shadow<REGIONS>(p.depth, pos, ng, f);
                }
                if (s.visibility > 0.0f)
                {
                    s.visibility *= DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos);
                }
            }
            visitor.light(s);
        }
        visit_local_lights<AREA, VIS_FILTER, MEDIUM, UNTESTED ? UNTESTED_RAYS : UNTESTED_RATIO>(
            pixel_lights<REGIONS>(p, f), pos, ng, n, lod, ~0u, visitor);
    }

    // the screen GI turned towards dir by the probes: x their luminance towards dir over at n, bounded as the spec
    // ratio
    float3 screen_towards(float3 dir)
    {
        GiSide side;
        const float3 e = screen_gi(p.ambient, px, side);
        GiData* gi = (GiData*)globals.gi;
        const float at_n = luminance(sample_irradiance_towards(gi, pos, n, n, v));
        const float at_dir = luminance(sample_irradiance_towards(gi, pos, n, dir, v));
        return e * (at_n > 0.0f ? clamp(at_dir / at_n, 0.0f, 2.0f) : 1.0f);
    }

    float3 diffuse_ambient(float3 dir)
    {
        if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return 0.0f; }
        if (p.ambient.gather_sh != TAU_BINDLESS_NONE) { return gather_ambient(p.ambient, px, dir); }
        if (p.ambient.gi != TAU_BINDLESS_NONE) { return screen_towards(dir); }
        if (globals.gi == 0u) { return sky_irradiance_over_pi(dir) * globals.ambient_scale; }
        GiData* gi = (GiData*)globals.gi;
        return sample_irradiance_towards(gi, pos, n, dir, v) / gi_world_exposure(gi);
    }

    // the screen GI's under its specular occlusion (the pixel's n.v); the reflection probes in its place where they
    // cover
    float3 specular_ambient(float3 dir, float roughness)
    {
        if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return 0.0f; }
        float3 env;
        float so = 1.0f;
        if (p.ambient.gather_sh != TAU_BINDLESS_NONE) { env = gather_ambient(p.ambient, px, dir); }
        else if (p.ambient.gi != TAU_BINDLESS_NONE)
        {
            const GiSide side = gi_side_unpack(getStorageImageUint(p.ambient.gi_side)[px]);
            bool has_diffuse;
            const float vis = screen_visibility<REGIONS>(p.ambient, p.depth, px, screen_ng(), side, has_diffuse);
            so = specular_occlusion(saturate(dot(n, v)), vis, roughness);
            env = screen_towards(dir) * so;
        }
        else if (globals.gi == 0u) { env = sky_specular(dir, roughness) * globals.ambient_scale; }
        else
        {
            GiData* gi = (GiData*)globals.gi;
            env = sample_irradiance_towards(gi, pos, n, dir, v) / gi_world_exposure(gi);
        }
        const uint64_t probes = pixel_probes<REGIONS>(f);
        if (probes == 0) { return env; }
        return refl_probe_environment(probes, env, so, pos, n, dir, roughness, diffuse_ambient(n) * occlusion(),
                                      globals.gi != 0u);
    }

    // the directional occlusion's factor on the screen GI's diffuse
    float occlusion()
    {
        if (p.ambient.gi == TAU_BINDLESS_NONE || p.ambient.occlusion == TAU_BINDLESS_NONE) { return 1.0f; }
        const GiSide side = gi_side_unpack(getStorageImageUint(p.ambient.gi_side)[px]);
        bool has_diffuse;
        return occlusion_diffuse(screen_visibility<REGIONS>(p.ambient, p.depth, px, screen_ng(), side, has_diffuse));
    }

    float3 standard(MaterialSample m)
    {
        return standard_radiance<AREA, MEDIUM, DENSE, UNTESTED, REGIONS>(p, px, pos, ng, m.normal, v, m.albedo,
                                                                         m.roughness, m.metallic, f, dm);
    }

    float exposure() { return globals.exposure; }
}

// a workgroup per tile of the class's list (both halves: one dispatch each); each of the class's pixels rebuilds its
// surface from the visibility buffer and takes the G-buffer's sample (decals and specular AA applied)
void direct_shade<C : IShadedClass, let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool,
                  let REGIONS : bool>(uint3 gid, uint3 ltid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    uint* t = (uint*)p.tiles;
    const uint tile_index = gid.y * p.max_dispatch + gid.x;
    if (tile_index >= t[TAU_VIS_TILES_COUNT + p.tile_list]) { return; }
    const uint tile = t[TAU_VIS_TILES_HEADER + p.tile_list * p.max_tiles + tile_index];
    const int2 xy = int2(tile & 0xFFFFu, tile >> 16) * int(TAU_VIS_TILE) + int2(ltid.xy);
    if (any(xy >= int2(globals.render_size))) { return; }
    const uint2 px = uint2(xy);
    const uint id = getStorageImageUint(p.vis)[px];
    if (id == TAU_VIS_NONE) { return; }
    const uint2 cluster = vis_cluster(p.clusters, id);
    if (instance_class(cluster.x) != p.list) { return; }
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f) { return; }
    RegionFrame f;
    const Pixel g = load_pixel<REGIONS>(p, px, depth, f);

    // a region pixel's surface through its region's camera
    VisSurface vs;
    if (REGIONS && f.region != 0u)
    {
        const ViewRegion r = view_region(f.region);
        vs = vis_surface_from(cluster, id, xy, r.view_proj, r.prev_view_proj, r.camera_pos.xyz);
    }
    else { vs = vis_surface(cluster, id, xy); }
    MaterialSample m = material_sample(vs.s);
    m.albedo = g.albedo;
    m.roughness = g.mat.x;
    m.metallic = g.mat.y;
    m.normal = g.n;
    m.emission = g.emission / max(globals.exposure, 1e-30f);
    ScreenLight<AREA, MEDIUM, DENSE, UNTESTED, REGIONS> light = {
        p, px, g.pos, g.ng, g.n, g.v, pixel_lod(p, px), f, pixel_maps<REGIONS>(f)
    };
    const float3 radiance = load_material<C>(vs.block).shade(vs.s, m, vs.tex, light);
    getStorageImage(p.out_hdr) [px] = float4(radiance * globals.exposure + g.emission, 1.0f);
}

// switches: cs_direct_light's
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_shade<C : IShadedClass, let AREA : bool, let MEDIUM : bool, let DENSE : bool, let UNTESTED : bool,
                     let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ direct_shade<C, AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, UNTESTED, REGIONS>(gid, ltid); }
