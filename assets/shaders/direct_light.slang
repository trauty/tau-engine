// the lit HDR from the G-buffer: sun, point/spot/area lights, emission and the ambient (the screen GI, the raw
// gather's under its view, the probes' irradiance without the screen GI, the sky x ambient_scale without GI),
// pre-exposed; ray shadows leave the drawn level.
// cs_direct_shade<C> lights a shaded class's pixels (albedo_shaded) with its shade() instead, over the resolve's tile
// lists; the plain entries leave them alone (skip_shaded)
import tau_globals;
import tau_gbuffer;
import tau_gi_screen;
import tau_irradiance;
import tau_lighting;
import tau_sampling;
import tau_sky;
import tau_classes;
import tau_vis_surface;

#include "tau/rhi/shader_shared.h"

static const uint CONTACT_STEPS = 12;
// a depth-buffer surface in front of the ray by more than this is not an occluder (m)
static const float CONTACT_THICKNESS = 0.03f;

// a short march towards the sun through the depth buffer, for the contact the cascades' normal offset and resolution
// lose; 0: occluded
float contact_shadow(uint depth_id, float3 pos, float3 ng, float jitter)
{
    const float3 o = pos + ng * 0.02f;
    for (uint i = 0; i < CONTACT_STEPS; i++)
    {
        const float3 q =
            o + globals.sun_dir.xyz * (globals.sun_contact_len * (float(i) + jitter) / float(CONTACT_STEPS));
        const float4 clip = mul(globals.view_proj, float4(q, 1.0f));
        if (clip.w <= 1e-4f) { return 1.0f; }
        const float3 ndc = clip.xyz / clip.w;
        const float2 uv = ndc.xy * 0.5f + 0.5f;
        if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return 1.0f; }
        const float d = getTexture(depth_id).Load(int3(int2(uv * float2(globals.render_size)), 0)).r;
        // reverse z: d > ndc.z is a surface in front of q, 1 - ndc.z / d its relative distance to q
        if (d > ndc.z * 1.0001f && (1.0f - ndc.z / d) * clip.w < CONTACT_THICKNESS) { return 0.0f; }
    }
    return 1.0f;
}

// the pixel's drawn level: its rays leave from past that level's error
DrawnLod pixel_lod(DirectLightParams p, uint2 px)
{ return drawn_lod(p.clusters, p.vis != 0u ? getStorageImageUint(p.vis)[px] : TAU_VIS_NONE); }

// the raw gather's nearest texel towards dir as the ambient's light (raw radiance)
float3 gather_ambient(DirectLightParams p, uint2 px, float3 dir)
{
    return gather_irradiance(p.gather_sh, p.gather_l1, gather_texel(px, p.gather_scale), dir) /
           max(globals.exposure, 1e-30f);
}

// the screen GI at the pixel: E / pi at the G-buffer's shading normal (raw radiance) and its side word
float3 screen_gi(DirectLightParams p, uint2 px, out GiSide side)
{
    side = gi_side_unpack(getStorageImageUint(p.gi_side)[px]);
    return getStorageImage(p.gi)[px].rgb / max(globals.exposure, 1e-30f);
}

// the visibility the screen GI's occlusion takes at the pixel: the directional occlusion's, without it the side
// word's near-field obscurance (specular only: has_diffuse false)
float screen_visibility(DirectLightParams p, uint2 px, float3 ng, GiSide side, out bool has_diffuse)
{
    has_diffuse = p.occlusion != 0u;
    if (!has_diffuse) { return side.ao; }
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    return occlusion_at(p.occlusion, p.occlusion_guide, p.occlusion_scale, px, depth, ng);
}

// the traced reflections at the pixel (raw radiance) and their weight: 1 below the threshold's top `fade`, fading to 0
// at it; 0 without them
float4 traced_reflection(DirectLightParams p, uint2 px, float roughness)
{
    if (p.refl == 0u || roughness >= globals.refl_rough_max) { return 0.0f; }
    const float4 r = getStorageImage(p.refl)[px];
    if (!(r.a > 0.0f)) { return 0.0f; }
    const float w = saturate((globals.refl_rough_max - roughness) / max(globals.refl_fade * globals.refl_rough_max, 1e-4f));
    return float4(r.rgb / max(globals.exposure, 1e-30f), w);
}

// the engine's model: the sun (filtered visibility or the cascades / a ray, contact shadows), the local lights and the
// ambient: the screen GI (the diffuse's light x the directional occlusion's factor, x the spec ratio the specular's
// under the specular occlusion), the raw gather under its view (its light for both), else the probes; raw radiance
float3 standard_radiance<let AREA : int>(DirectLightParams p, uint2 px, float3 pos, float3 ng, float3 n, float3 v,
                                         float3 albedo, float roughness, float metallic)
{
    const DrawnLod lod = pixel_lod(p, px);
    float3 radiance;
    if (p.sun_vis != 0u)
    {
        const float sv = getStorageImage(p.sun_vis)[px].x;
        radiance = eval_sun_unshadowed(ng, n, v, albedo, roughness, metallic) * (sv >= 0.0f ? sv : 1.0f);
    }
    else
    {
        radiance = eval_sun(pos, ng, n, v, albedo, roughness, metallic, lod);
    }
    const bool maps = (globals.sun_flags & TAU_SUN_MAPS) != 0u;
    if (maps && globals.sun_contact_len > 0.0f && any(radiance > 0.0f))
    {
        radiance *= contact_shadow(p.depth, pos, ng, 0.0f);
    }
    radiance += eval_local_lights<AREA>(p.lights, pos, ng, n, v, albedo, roughness, metallic, lod);
    // eval_brdf_cos's diffuse (1 - F) over the ambient: about 1 - F0
    const float3 kd = albedo * (1.0f - metallic) * (1.0f - lerp(float3(0.04f), albedo, metallic));
    const float3 spec_dir = specular_dominant_dir(n, v, roughness);
    // the ambient's light: diffuse (E / pi) and the specular's prefiltered light (under its specular occlusion)
    float3 diffuse = 0.0f, env = 0.0f;
    if (p.gather_sh != 0u)
    {
        diffuse = gather_ambient(p, px, n);
        env = diffuse;
    }
    else if (p.gi != 0u)
    {
        GiSide side;
        const float3 e = screen_gi(p, px, side);
        bool has_diffuse;
        const float vis = screen_visibility(p, px, ng, side, has_diffuse);
        diffuse = e * (has_diffuse ? occlusion_diffuse(vis) : 1.0f);
        env = e * side.spec_ratio * specular_occlusion(saturate(dot(n, v)), vis, roughness);
    }
    else if (globals.gi != 0u)
    {
        // the specular's light: the probes read towards its dominant direction with the diffuse read's weights
        GiData* gi = (GiData*)globals.gi;
        const float inv = 1.0f / gi_world_exposure(gi);
        diffuse = sample_irradiance_pair(gi, pos, n, spec_dir, v, env) * inv;
        env *= inv;
    }
    else if (globals.ambient_scale > 0.0f)
    {
        diffuse = sky_irradiance_over_pi(n) * globals.ambient_scale;
        env = sky_specular(spec_dir, roughness) * globals.ambient_scale;
    }
    // the traced reflections in its place below their threshold (they see their own occluders: no specular occlusion)
    const float4 refl = traced_reflection(p, px, roughness);
    return radiance + kd * diffuse + lerp(env, refl.rgb, refl.a) * env_brdf(n, v, albedo, roughness, metallic);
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

// depth > 0: something drawn
Pixel load_pixel(DirectLightParams p, uint2 px, float depth)
{
    Pixel o;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    const float3 rel = w.xyz / w.w;
    o.pos = globals.camera_pos.xyz + rel;
    o.v = normalize(-rel);
    const float4 nrm = getStorageImage(p.normal)[px];
    o.n = oct_decode(nrm.xy);
    o.ng = oct_decode(nrm.zw);
    o.albedo = getTexture(p.albedo).Load(int3(px, 0)).rgb;
    o.mat = getStorageImage(p.material)[px].rg;
    o.emission = getStorageImage(p.emissive)[px].rgb;
    return o;
}

// AREA = 0: no slot holds an area light, the LTC code compiled out
void direct_light<let AREA : int>(uint3 tid)
{
    const DirectLightParams p = getBufferAs<DirectLightParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out_hdr = getStorageImage(p.out_hdr);
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    if (depth <= 0.0f)
    {
        out_hdr[tid.xy] = float4(sky_background(tid.xy) * globals.exposure, 1.0f);
        return;
    }
    // a shaded class's pixel (the sky's albedo alpha is 0 too)
    if (p.skip_shaded != 0u && albedo_shaded(getTexture(p.albedo).Load(int3(tid.xy, 0)).a)) { return; }
    const Pixel px = load_pixel(p, tid.xy, depth);
    const float3 radiance =
        standard_radiance<AREA>(p, tid.xy, px.pos, px.ng, px.n, px.v, px.albedo, px.mat.x, px.mat.y);
    out_hdr[tid.xy] = float4(radiance * globals.exposure + px.emission, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light(uint3 tid: SV_DispatchThreadID) { direct_light<0>(tid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_light_area(uint3 tid: SV_DispatchThreadID) { direct_light<1>(tid); }

// the light at a screen pixel for a shaded class: the same lights, shadows and ambient as the engine's model
struct ScreenLight<let AREA : int> : ILightContext
{
    DirectLightParams p;
    uint2 px;
    float3 pos;
    float3 ng;
    // the G-buffer's shading normal (the ratio's Lambert weight)
    float3 n;
    float3 v;
    DrawnLod lod;

    void each_light<V : ILightVisitor>(inout V visitor)
    {
        LightSample s;
        if (sun_sample(ng, s))
        {
            if (s.visibility > 0.0f && any(s.illuminance > 0.0f))
            {
                if (p.sun_vis != 0u)
                {
                    const float sv = getStorageImage(p.sun_vis)[px].x;
                    s.visibility = sv >= 0.0f ? sv : 1.0f;
                }
                else
                {
                    s.visibility = sun_visibility(pos, ng, lod);
                }
                const bool maps = (globals.sun_flags & TAU_SUN_MAPS) != 0u;
                if (maps && globals.sun_contact_len > 0.0f && s.visibility > 0.0f)
                {
                    s.visibility *= contact_shadow(p.depth, pos, ng, 0.0f);
                }
            }
            visitor.light(s);
        }
        visit_local_lights<AREA>(p.lights, pos, ng, n, lod, visitor);
    }

    // the screen GI turned towards dir by the probes: x their luminance towards dir over at n, bounded as the spec
    // ratio
    float3 screen_towards(float3 dir)
    {
        GiSide side;
        const float3 e = screen_gi(p, px, side);
        GiData* gi = (GiData*)globals.gi;
        const float at_n = luminance(sample_irradiance_towards(gi, pos, n, n, v));
        const float at_dir = luminance(sample_irradiance_towards(gi, pos, n, dir, v));
        return e * (at_n > 0.0f ? clamp(at_dir / at_n, 0.0f, 2.0f) : 1.0f);
    }

    float3 diffuse_ambient(float3 dir)
    {
        if (p.gather_sh != 0u) { return gather_ambient(p, px, dir); }
        if (p.gi != 0u) { return screen_towards(dir); }
        if (globals.gi == 0u) { return sky_irradiance_over_pi(dir) * globals.ambient_scale; }
        GiData* gi = (GiData*)globals.gi;
        return sample_irradiance_towards(gi, pos, n, dir, v) / gi_world_exposure(gi);
    }

    // the screen GI's under its specular occlusion (the pixel's n.v)
    float3 specular_ambient(float3 dir, float roughness)
    {
        if (p.gather_sh != 0u) { return gather_ambient(p, px, dir); }
        if (p.gi != 0u)
        {
            const GiSide side = gi_side_unpack(getStorageImageUint(p.gi_side)[px]);
            bool has_diffuse;
            const float vis = screen_visibility(p, px, ng, side, has_diffuse);
            return screen_towards(dir) * specular_occlusion(saturate(dot(n, v)), vis, roughness);
        }
        if (globals.gi == 0u) { return sky_specular(dir, roughness) * globals.ambient_scale; }
        GiData* gi = (GiData*)globals.gi;
        return sample_irradiance_towards(gi, pos, n, dir, v) / gi_world_exposure(gi);
    }

    // the directional occlusion's factor on the screen GI's diffuse
    float occlusion()
    {
        if (p.gi == 0u || p.occlusion == 0u) { return 1.0f; }
        const GiSide side = gi_side_unpack(getStorageImageUint(p.gi_side)[px]);
        bool has_diffuse;
        return occlusion_diffuse(screen_visibility(p, px, ng, side, has_diffuse));
    }

    float3 standard(MaterialSample m)
    { return standard_radiance<AREA>(p, px, pos, ng, m.normal, v, m.albedo, m.roughness, m.metallic); }

    float exposure() { return globals.exposure; }
}

// a workgroup per tile of the class's list (both halves: one dispatch each); each of the class's pixels rebuilds its
// surface from the visibility buffer and takes the G-buffer's sample (decals and specular AA applied)
void direct_shade<C : IShadedClass, let AREA : int>(uint3 gid, uint3 ltid)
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
    const Pixel g = load_pixel(p, px, depth);

    const VisSurface vs = vis_surface(cluster, id, xy);
    MaterialSample m = material_sample(vs.s);
    m.albedo = g.albedo;
    m.roughness = g.mat.x;
    m.metallic = g.mat.y;
    m.normal = g.n;
    m.emission = g.emission / max(globals.exposure, 1e-30f);
    ScreenLight<AREA> light = { p, px, g.pos, g.ng, g.n, g.v, pixel_lod(p, px) };
    const float3 radiance = load_material<C>(vs.block).shade(vs.s, m, vs.tex, light);
    getStorageImage(p.out_hdr) [px] = float4(radiance * globals.exposure + g.emission, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_shade<C : IShadedClass>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ direct_shade<C, 0>(gid, ltid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_direct_shade_area<C : IShadedClass>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ direct_shade<C, 1>(gid, ltid); }
