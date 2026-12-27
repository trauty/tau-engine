// the lit HDR from the G-buffer: directional light, point/spot/area lights, emission and the ambient (the screen GI,
// the raw gather's under its view, the probes' irradiance without the screen GI, the sky x ambient_scale without GI),
// pre-exposed; ray shadows leave the drawn level, in passes of their own.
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
import tau_lists;
import tau_refl_probes;
import tau_screen_ambient;
import tau_sky;
import tau_classes;
import tau_fog;
import tau_regions;
import tau_shadow;
import tau_sway_rays;
import tau_vis_surface;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(DirectLightParams, params);

// the pixel's drawn level: its rays leave from past that level's error
DrawnLod pixel_lod(DirectLightParams p, uint2 px)
{ return drawn_lod(p.clusters, p.vis != TAU_BINDLESS_NONE ? getStorageImageUint(p.vis)[px] : TAU_VIS_NONE); }

// the traced reflections at the pixel (raw radiance) and their weight; 0 without them
float4 traced_reflection(DirectLightParams p, uint2 px, float roughness, float metallic)
{
    const float w = traced_weight(roughness, metallic);
    if (p.refl == TAU_BINDLESS_NONE || w <= 0.0f) { return 0.0f; }
    const float4 r = getStorageImage(p.refl)[px];
    if (!(r.a > 0.0f)) { return 0.0f; }
    return float4(r.rgb / max(globals.exposure, 1e-30f), w);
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

SurfaceBrdf pixel_brdf(Pixel px) { return surface_brdf(px.n, px.v, px.albedo, px.mat.x, px.mat.y); }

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

LightTiles pixel_tiles<let REGIONS : bool>(DirectLightParams p, uint2 px, RegionFrame f)
{ return light_tiles(p.light_tiles, px, globals.render_size.x, REGIONS ? f.region : 0u); }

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

uint2 tile_grid() { return (globals.render_size + TAU_LIGHT_TILE - 1u) / TAU_LIGHT_TILE; }

// the light tile a group of an indirect dispatch works on (lists: ray_tiles, dir_rays); false: none, the last row of
// groups runs past the list
bool listed_tile(uint* list, uint2 gid, out uint tile)
{
    const uint slot = list_group(gid);
    tile = slot < list_count(list, 0u) ? list[TAU_LIST_HEAD + slot] : ~0u;
    return tile != ~0u;
}

uint2 tile_corner(uint tile) { return uint2(tile % tile_grid().x, tile / tile_grid().x) * TAU_LIGHT_TILE; }

// a tile's words in dir_rays: whether it is listed, a bit per pixel
uint* dir_ray_tile(uint tile)
{ return (uint*)params.dir_rays + TAU_LIST_HEAD + tile_grid().x * tile_grid().y + tile * 3u; }

// the wave's pixels of one tile whose directional light waits for a ray (cs_direct_dir_rays)
void list_dir_rays(uint2 px, bool ray)
{
    if (!WaveActiveAnyTrue(ray)) { return; }
    const uint2 at = px % TAU_LIGHT_TILE;
    const uint bit = at.y * TAU_LIGHT_TILE + at.x;
    const uint2 bits = !ray ? uint2(0u) : bit < 32u ? uint2(1u << bit, 0u) : uint2(0u, 1u << (bit - 32u));
    const uint2 all_bits = WaveActiveBitOr(bits);
    if (!WaveIsFirstLane()) { return; }
    const uint2 xy = px / TAU_LIGHT_TILE;
    const uint tile = xy.y * tile_grid().x + xy.x;
    uint* t = dir_ray_tile(tile);
    InterlockedOr(t[1], all_bits.x);
    InterlockedOr(t[2], all_bits.y);
    uint listed;
    InterlockedAdd(t[0], 1u, listed);
    if (listed != 0u) { return; }
    uint* list = (uint*)params.dir_rays;
    list[TAU_LIST_HEAD + list_grow(list, 0u, 1u, 1u)] = tile;
}

uint2* ray_mask(uint2 px) { return (uint2*)params.ray_mask + (px.y * globals.render_size.x + px.x); }

// the local lights' rays cs_direct_rays traced, read only where a light needs its bit (a pixel taking no ray has no
// mask)
struct MaskRays : ILightRays
{
    uint2 px;

    float visibility(uint k, float3 l, float dist)
    { return params.ray_mask == 0u || light_bit(*ray_mask(px), k) ? 1.0f : 0.0f; }
}

// AREA = 0: no slot holds an area light, the LTC code compiled out; MEDIUM = 0: no light reaches into the medium, its
// transmittance compiled out, 2: the dense volumes too; DENSE: the scene holds dense volumes (the directional light
// through them); UNTESTED: the brightest untested lights a ray each (UNTESTED_RAYS). No rays here: the local lights'
// come as masks, the directional light's follow (cs_direct_dir_rays)
void direct_light<let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    uint3 tid)
{
    const DirectLightParams p = params;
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
    const SurfaceBrdf b = pixel_brdf(px);
    // read ahead of the directional light's branch: faster than between the two
    const LightRefs lights = pixel_lights<REGIONS>(p, f);
    const LightTiles tiles = pixel_tiles<REGIONS>(p, tid.xy, f);
    const MaskRays rays = { tid.xy };
    // the pixels outside the cascades wait for a ray
    bool dir_ray = false;
    float3 radiance;
    if (p.dir_light_vis != TAU_BINDLESS_NONE)
    {
        radiance = filtered_dir_light<DENSE>(p, tid.xy, px.pos, px.ng, px.n, px.v, b);
    }
    else { radiance = eval_dir_light_maps<DENSE>(pixel_maps<REGIONS>(f), px.pos, px.ng, px.n, px.v, b, dir_ray); }
    radiance += eval_local_lights<AREA, MEDIUM, UNTESTED>(lights, tiles, px.pos, px.ng, px.n, px.v, b, rays);
    radiance = with_ambient<REGIONS>(p, tid.xy, px.pos, px.ng, px.n, px.v, b, f, radiance);
    out_hdr[tid.xy] = float4(radiance * globals.exposure + px.emission, 1.0f);
    if (params.dir_rays != 0u) { list_dir_rays(tid.xy, dir_ray); }
}

// switches: AREA some slot holds an area light, MEDIUM some light reaches into the medium, DENSE the scene holds
// dense volumes, UNTESTED a shadowed light around the view has an untested share, REGIONS the view has regions
// (regions.h)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light<let AREA : bool, let MEDIUM : bool, let DENSE : bool, let UNTESTED : bool, let REGIONS : bool>(
    uint3 tid: SV_DispatchThreadID)
{ direct_light<AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, UNTESTED, REGIONS>(tid); }

// after cs_direct_light: the directional light by a ray at the pixels it listed, added to the image; dispatched by
// dir_rays. switches: cs_direct_light's, SWAYS the world has plants
[shader("compute")]
[numthreads(TAU_LIGHT_TILE, TAU_LIGHT_TILE, 1)]
void cs_direct_dir_rays<let DENSE : bool, let REGIONS : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                                               uint3 ltid: SV_GroupThreadID)
{
    const DirectLightParams p = params;
    uint tile;
    if (!listed_tile((uint*)params.dir_rays, gid.xy, tile)) { return; }
    uint* t = dir_ray_tile(tile);
    if (!light_bit(uint2(t[1], t[2]), ltid.y * TAU_LIGHT_TILE + ltid.x)) { return; }
    const uint2 xy = tile_corner(tile) + ltid.xy;
    RegionFrame f;
    const Pixel px = load_pixel<REGIONS>(p, xy, getTexture(p.depth).Load(int3(xy, 0)).r, f);
    const float3 start = drawn_ray_origin<SWAYS>(px.pos, px.ng, pixel_lod(p, xy));
    const float3 radiance = eval_dir_light_ray<DENSE>(px.pos, start, px.ng, px.n, px.v, pixel_brdf(px));
    if (all(radiance <= 0.0f)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    out_hdr[xy] = float4(out_hdr[xy].rgb + radiance * globals.exposure, 1.0f);
}

// ahead of cs_direct_light: the local lights' shadow rays in the tiles cs_light_tiles listed, into their pixels' masks
// (the shaded classes' pixels trace their own: a class may ask for the engine's model with its own sample). switches:
// cs_direct_light's; the area lights always there, the medium (it only ranks the untested shares) too
[shader("compute")]
[numthreads(TAU_LIGHT_TILE, TAU_LIGHT_TILE, 1)]
void cs_direct_rays<let UNTESTED : bool, let REGIONS : bool>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{
    const DirectLightParams p = params;
    uint tile;
    if (!listed_tile((uint*)params.ray_tiles, gid.xy, tile)) { return; }
    const uint2 xy = tile_corner(tile) + ltid.xy;
    if (any(xy >= globals.render_size)) { return; }
    const float depth = getTexture(p.depth).Load(int3(xy, 0)).r;
    if (depth <= 0.0f || (p.skip_shaded != 0u && albedo_shaded(getTexture(p.albedo).Load(int3(xy, 0)).a))) { return; }
    RegionFrame f;
    const Pixel px = load_pixel<REGIONS>(p, xy, depth, f);
    *ray_mask(xy) = direct_light_rays<UNTESTED>(
        pixel_lights<REGIONS>(p, f), pixel_tiles<REGIONS>(p, xy, f), px.pos, px.ng, px.n, px.v, pixel_brdf(px),
        pixel_lod(p, xy));
}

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
                if (p.dir_light_vis != TAU_BINDLESS_NONE) { s.visibility = filtered_visibility(p, px); }
                else { s.visibility = dir_light_visibility(dm, pos, ng, lod); }
                if (s.visibility > 0.0f) { s.visibility *= dir_light_medium_t<DENSE>(pos); }
            }
            visitor.light(s);
        }
        const PixelRays rays = { pos, ng, lod };
        visit_local_lights<AREA, VIS_FILTER, MEDIUM, UNTESTED ? UNTESTED_RAYS : UNTESTED_RATIO>(
            pixel_lights<REGIONS>(p, f), pixel_tiles<REGIONS>(p, px, f), pos, ng, n, rays, ~0u, visitor);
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
        if (p.ambient.gather != TAU_BINDLESS_NONE) { return gather_ambient(p.ambient, px, dir); }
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
        if (p.ambient.gather != TAU_BINDLESS_NONE) { env = gather_ambient(p.ambient, px, dir); }
        else if (p.ambient.gi != TAU_BINDLESS_NONE)
        {
            const GiSide side = gi_side_unpack(getStorageImageUint(p.ambient.gi_side)[px]);
            bool has_diffuse;
            const float vis = screen_visibility<REGIONS>(p.ambient, p.depth, px, screen_ng(), side, has_diffuse);
            so = specular_occlusion(saturate(dot(n, v)), vis, roughness);
            // without the directional occlusion the GI's own rays saw it
            env = screen_towards(dir) * (has_diffuse ? so : 1.0f);
        }
        else if (globals.gi == 0u) { env = sky_specular(dir, roughness) * globals.ambient_scale; }
        else
        {
            GiData* gi = (GiData*)globals.gi;
            env = sample_irradiance_towards(gi, pos, n, dir, v) / gi_world_exposure(gi);
        }
        const uint64_t probes = pixel_probes<REGIONS>(f);
        if (probes == 0) { return env; }
        return refl_probe_environment(probes, env, so, pos, n, dir, roughness, diffuse_ambient(n), globals.gi != 0u);
    }

    // the directional occlusion's factor on the screen GI's diffuse
    float occlusion()
    {
        if (p.ambient.gi == TAU_BINDLESS_NONE || p.ambient.occlusion == TAU_BINDLESS_NONE) { return 1.0f; }
        const GiSide side = gi_side_unpack(getStorageImageUint(p.ambient.gi_side)[px]);
        bool has_diffuse;
        return occlusion_factor(screen_visibility<REGIONS>(p.ambient, p.depth, px, screen_ng(), side, has_diffuse));
    }

    float3 standard(MaterialSample m)
    {
        const SurfaceBrdf b = surface_brdf(m.normal, v, m.albedo, m.roughness, m.metallic);
        float3 radiance;
        if (p.dir_light_vis != TAU_BINDLESS_NONE)
        {
            radiance = filtered_dir_light<DENSE>(p, px, pos, ng, m.normal, v, b);
        }
        else { radiance = eval_dir_light_in<DENSE>(dm, pos, ng, m.normal, v, b, lod); }
        const PixelRays rays = { pos, ng, lod };
        radiance += eval_local_lights<AREA, MEDIUM, UNTESTED>(
            pixel_lights<REGIONS>(p, f), pixel_tiles<REGIONS>(p, px, f), pos, ng, m.normal, v, b, rays);
        return with_ambient<REGIONS>(p, px, pos, ng, m.normal, v, b, f, radiance);
    }

    float exposure() { return globals.exposure; }
}

// a workgroup per tile of the class's lists (a dispatch each); each of the class's pixels rebuilds its
// surface from the visibility buffer and takes the G-buffer's sample (decals and specular AA applied)
void direct_shade<C : IShadedClass, let AREA : int, let MEDIUM : int, let DENSE : bool, let UNTESTED : bool,
                  let REGIONS : bool, let SWAYS : bool>(uint3 gid, uint3 ltid)
{
    const DirectLightParams p = params;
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
        vs = vis_surface_from<SWAYS>(cluster, id, xy, r.view_proj, r.prev_view_proj, r.camera_pos.xyz);
    }
    else { vs = vis_surface<SWAYS>(cluster, id, xy); }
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
{ direct_shade<C, AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, UNTESTED, REGIONS, false>(gid, ltid); }

// the tiles that show what bends in the wind
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_shade_sways<C : IShadedClass, let AREA : bool, let MEDIUM : bool, let DENSE : bool,
                           let UNTESTED : bool, let REGIONS : bool>(uint3 gid: SV_GroupID,
                                                                    uint3 ltid: SV_GroupThreadID)
{ direct_shade<C, AREA ? 1 : 0, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, UNTESTED, REGIONS, true>(gid, ltid); }
