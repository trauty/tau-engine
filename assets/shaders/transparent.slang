// the transparent domain (transparency.h), forward over the fogged image: level-0 meshlets back to front, a
// double-sided one's back faces before its front faces, depth-tested against the opaque surfaces (a view region's
// through its camera, clipped at its exit, against a depth of its own; a clipped instance at its plane too), blended dst = colour + dst x transmittance
// (dual source). Thin surfaces: of the covered share (alpha) the transmission x (1 - F) passes
// tinted by the albedo (no refraction offset), the rest reflects and scatters with the albedo x (1 - transmission). Lit
// by the directional light and the light grid's lights through the shadow maps (fixed taps, else rays), the GI from
// the froxels' SH (the probes outside the grid), the reflection probes over the specular ambient at ao 1; fogged at
// its own depth.
//   ms_transparent: a workgroup per entry at pc.material_buffer (a level-0 meshlet of the instance pc.custom_data,
//   | TAU_TRANSPARENT_BACK: its back faces, else its front faces; the other side culled here)
//   vs_transparent: without mesh shaders, an entry's triangle slots (tau_meshlet), the side test per corner
//   fs_transparent<C>, fs_transparent_shaded<C> (shade() through TransparentLight), fs_transparent_plain (no class);
//   each with the switch FULL: the local lights through the medium, the dense volumes and the per-pixel lights' share,
//   off where the view has none of them (any of the three costs the registers of all); UNTESTED: the brightest
//   untested lights a ray each (UNTESTED_RAYS)
import tau_brdf;
import tau_classes;
import tau_fog;
import tau_gbuffer;
import tau_irradiance;
import tau_lighting;
import tau_material;
import tau_meshlet;
import tau_refl_probes;
import tau_shadow;
import tau_sh;
import tau_sky;
import tau_tier;
import tau_view;
import tau_vis_surface;

#include "tau/rhi/shader_shared.h"

// the roughness floor: a sharper lobe is a single texel's sparkle
static const float ROUGHNESS_MIN = 0.03f;

TransparentParams* params() { return (TransparentParams*)pc.object_buffer; }

struct TransparentVertex
{
    float4 position : SV_Position;
    // TransparentParams' clip (a view region's exit), object_clip (the instance's plane)
    float clip[2] : SV_ClipDistance;
};

// the vertex path's: the fragments' input (TransparentInput) and the clip distances
struct TransparentVertexOut
{
    float4 position : SV_Position;
    float clip[2] : SV_ClipDistance;
    nointerpolation uint id : TEXCOORD0;
};

struct TransparentPrimitive
{
    uint id : SV_PrimitiveID;
    bool cull : SV_CullPrimitive;
};

// the fragments' input: the vertex path adds the id (the mesh path's comes as SV_PrimitiveID)
struct TransparentInput
{
    float4 position : SV_Position;
    nointerpolation uint id : TEXCOORD0;
};

[RenderTargetsConfig]
struct TransparentOut
{
    // premultiplied, pre exposed
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(0)]]
    float4 color : SV_Target0;
    // the per-channel transmittance, the blend's second source
    [[vk::location(0), vk::index(1)]]
    float4 trans : SV_Target1;
};

// per triangle its (absolute) meshlet << TAU_MESHLET_TRIANGLE_BITS | triangle: vis_surface's naming
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_transparent")]
void ms_transparent(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                    out vertices TransparentVertex verts[TAU_MESHLET_MAX_VERTICES],
                    out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                    out primitives TransparentPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    Instance* inst = (Instance*)globals.instances + pc.custom_data;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const uint entry = ((uint*)pc.material_buffer)[gid.x];
    const uint local = entry & ~TAU_TRANSPARENT_BACK;
    const bool back = (entry & TAU_TRANSPARENT_BACK) != 0u;
    if (local >= part.lods[0].meshlet_count)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint meshlet = part.lods[0].first_meshlet + local;
    const Meshlet m = ((Meshlet*)part.meshlets)[meshlet];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        const float3 w = mul(inst.world, float4(part_position(part, meshlet_vertex(part, m, lane)), 1.0f));
        TransparentVertex o;
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip[0] = dot(params().clip.xyz, w) + params().clip.w;
        o.clip[1] = dot(params().object_clip.xyz, w) + params().object_clip.w;
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = meshlet << TAU_MESHLET_TRIANGLE_BITS | t;
        // its side as vis_surface takes it: the winding's normal through the normal matrix, towards the camera
        const uint3 tri = meshlet_triangle(part, m, t);
        const float3 o0 = part_position(part, tri.x);
        const float3 ng = mul(inst.normal, float4(cross(part_position(part, tri.y) - o0,
                                                        part_position(part, tri.z) - o0), 0.0f));
        const float3 w0 = mul(inst.world, float4(o0, 1.0f));
        prims[t].cull = (dot(ng, globals.camera_pos.xyz - w0) >= 0.0f) == back;
    }
}

[shader("vertex")]
TransparentVertexOut vs_transparent(uint vid: SV_VulkanVertexID)
{
    const SlotCorner s = group_corner(vid);
    Instance* inst = (Instance*)globals.instances + pc.custom_data;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const uint entry = ((uint*)pc.material_buffer)[s.group];
    const uint local = entry & ~TAU_TRANSPARENT_BACK;
    const bool back = (entry & TAU_TRANSPARENT_BACK) != 0u;
    TransparentVertexOut o;
    o.position = SLOT_CULLED;
    o.clip = { 1.0f, 1.0f };
    o.id = 0u;
    if (local >= part.lods[0].meshlet_count) { return o; }
    const uint meshlet = part.lods[0].first_meshlet + local;
    const Meshlet m = ((Meshlet*)part.meshlets)[meshlet];
    if (s.triangle >= meshlet_triangle_count(m)) { return o; }
    // the mesh entry's side test, the same in each corner
    const uint3 tri = meshlet_triangle(part, m, s.triangle);
    const float3 o0 = part_position(part, tri.x);
    const float3 ng =
        mul(inst.normal, float4(cross(part_position(part, tri.y) - o0, part_position(part, tri.z) - o0), 0.0f));
    const float3 w0 = mul(inst.world, float4(o0, 1.0f));
    if ((dot(ng, globals.camera_pos.xyz - w0) >= 0.0f) == back) { return o; }
    const float3 w = mul(inst.world, float4(part_position(part, tri[s.corner]), 1.0f));
    o.position = mul(globals.view_proj, float4(w, 1.0f));
    o.clip[0] = dot(params().clip.xyz, w) + params().clip.w;
    o.clip[1] = dot(params().object_clip.xyz, w) + params().object_clip.w;
    o.id = meshlet << TAU_MESHLET_TRIANGLE_BITS | s.triangle;
    return o;
}

// E / pi arriving around d (raw): the froxels' GI SH where the grid holds pos, else the probes, the sky x
// ambient_scale without GI; 0 with the surfaces' GI off
float3 transparent_irradiance(float3 pos, float3 d, float3 v)
{
    if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return 0.0f; }
    float4 r, g, b;
    if (froxel_gi_sh(fog_data(), pos, r, g, b))
    {
        return float3(sh_irradiance_over_pi(r, d), sh_irradiance_over_pi(g, d), sh_irradiance_over_pi(b, d)) /
               max(globals.exposure, 1e-30f);
    }
    if (globals.gi == 0) { return sky_irradiance_over_pi(d) * globals.ambient_scale; }
    GiData* gi = (GiData*)globals.gi;
    return sample_irradiance(gi, pos, d, v) / gi_world_exposure(gi);
}

// transparent_irradiance around n and around r, the froxels' SH fetched once for both
void transparent_irradiance2(float3 pos, float3 v, float3 n, float3 r, out float3 en, out float3 er)
{
    float4 sr, sg, sb;
    if (froxel_gi_sh(fog_data(), pos, sr, sg, sb))
    {
        const float e = max(globals.exposure, 1e-30f);
        en = float3(sh_irradiance_over_pi(sr, n), sh_irradiance_over_pi(sg, n), sh_irradiance_over_pi(sb, n)) / e;
        er = float3(sh_irradiance_over_pi(sr, r), sh_irradiance_over_pi(sg, r), sh_irradiance_over_pi(sb, r)) / e;
        return;
    }
    en = transparent_irradiance(pos, n, v);
    er = transparent_irradiance(pos, r, v);
}

// the light at a transparent surface; n: the shading normal on the viewer's side; FULL: the _full kernels' terms
struct TransparentLight<let FULL : int, let UNTESTED : bool> : ILightContext
{
    float3 pos;
    float3 ng;
    float3 n;
    float3 v;
    LightRefs lights;

    void each_light<V : ILightVisitor>(inout V visitor)
    {
        LightSample s;
        if (dir_light_sample(ng, s))
        {
            if (s.visibility > 0.0f && any(s.illuminance > 0.0f))
            {
                // a region's glass: its globals hold its own cascades (dir_light_shadows::fill_region_globals)
                s.visibility = dir_light_visibility(dir_light_maps(), pos, ng, no_drawn_lod());
                if (s.visibility > 0.0f)
                {
                    s.visibility *=
                        FULL != 0 ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos);
                }
            }
            visitor.light(s);
        }
        visit_local_lights<1, VIS_FILTER, FULL != 0 ? 2 : 0, UNTESTED ? UNTESTED_RAYS : UNTESTED_RATIO>(
            lights, pos, ng, n, no_drawn_lod(), ~0u, visitor);
    }

    float3 diffuse_ambient(float3 dir) { return transparent_irradiance(pos, dir, v); }

    // the GI towards dir, the reflection probes in its place where they cover
    float3 specular_ambient(float3 dir, float roughness)
    {
        if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return 0.0f; }
        return refl_probe_environment(globals.refl_probes, transparent_irradiance(pos, dir, v), 1.0f, pos, n, dir,
                                      roughness, diffuse_ambient(n), globals.gi != 0u);
    }

    float occlusion() { return 1.0f; }

    float3 standard(MaterialSample m) { return transparent_standard<FULL, UNTESTED>(this, m); }

    float exposure() { return globals.exposure; }
}

// the engine's model at a transparent surface (raw, no emission): the directional light and the grid's lights and the
// GI on the scattering share albedo x (1 - transmission), the specular environment (the GI along the reflection, the
// probes over it) x the environment BRDF
float3 transparent_standard<let FULL : int, let UNTESTED : bool>(TransparentLight<FULL, UNTESTED> c, MaterialSample m)
{
    const float3 alb = m.albedo * (1.0f - m.transmission);
    float3 radiance =
        FULL != 0
            ? eval_dir_light_in<true>(dir_light_maps(), c.pos, c.ng, m.normal, c.v, alb, m.roughness, m.metallic,
                                      no_drawn_lod())
            : eval_dir_light_in<false>(dir_light_maps(), c.pos, c.ng, m.normal, c.v, alb, m.roughness, m.metallic,
                                       no_drawn_lod());
    radiance += eval_local_lights<1, FULL != 0 ? 2 : 0, UNTESTED>(c.lights, c.pos, c.ng, m.normal, c.v, alb,
                                                                  m.roughness, m.metallic, no_drawn_lod());
    if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return radiance; }
    float3 gi, li;
    transparent_irradiance2(c.pos, c.v, m.normal, reflect(-c.v, m.normal), gi, li);
    const float3 kd = ambient_diffuse_weight(alb, m.albedo, m.metallic);
    const float3 dir = specular_dominant_dir(m.normal, c.v, m.roughness);
    const float3 env =
        refl_probe_environment(globals.refl_probes, li, 1.0f, c.pos, m.normal, dir, m.roughness, gi, globals.gi != 0u);
    return radiance + kd * gi + env * env_brdf(m.normal, c.v, m.albedo, m.roughness, m.metallic);
}

// a transparent material's surface and its radiance: a class's surface() with the engine's model or its shade(), or the
// defaults of a classless one
interface ITransparentShade
{
    MaterialSample surface(uint block, SurfaceInput s, GradLod tex);
    float3 radiance<L : ILightContext>(uint block, SurfaceInput s, MaterialSample m, GradLod tex, L light);
}

struct PlainTransparent : ITransparentShade
{
    MaterialSample surface(uint block, SurfaceInput s, GradLod tex) { return material_sample(s); }
    float3 radiance<L : ILightContext>(uint block, SurfaceInput s, MaterialSample m, GradLod tex, L light)
    { return light.standard(m); }
}

struct ClassTransparent<C : IMaterialClass> : ITransparentShade
{
    MaterialSample surface(uint block, SurfaceInput s, GradLod tex) { return load_material<C>(block).surface(s, tex); }
    float3 radiance<L : ILightContext>(uint block, SurfaceInput s, MaterialSample m, GradLod tex, L light)
    { return light.standard(m); }
}

struct ShadedTransparent<C : IShadedClass> : ITransparentShade
{
    MaterialSample surface(uint block, SurfaceInput s, GradLod tex) { return load_material<C>(block).surface(s, tex); }
    float3 radiance<L : ILightContext>(uint block, SurfaceInput s, MaterialSample m, GradLod tex, L light)
    { return load_material<C>(block).shade(s, m, tex, light); }
}

TransparentOut transparent_main<G : ITransparentShade, let FULL : int, let UNTESTED : bool>(TransparentInput vtx,
                                                                                            uint primitive_id)
{
    const int2 px = int2(vtx.position.xy);
    // read after the position, as before the vertex path
    const uint id = TAU_VERTEX_RASTER ? vtx.id : primitive_id;
    const VisSurface vs = vis_surface(uint2(pc.custom_data, id >> TAU_MESHLET_TRIANGLE_BITS), id, px);
    G shade;
    MaterialSample m = shade.surface(vs.block, vs.s, vs.tex);
    const float3 v = vs.s.view;
    // a normal map turning away from the viewer
    const float nv0 = dot(m.normal, v);
    if (nv0 < 1e-3f) { m.normal = normalize(m.normal + vs.s.geo_normal * (1e-3f - nv0)); }
    m.roughness = max(specular_aa_roughness(m.roughness, m.normal_len, vs.var_ss), ROUGHNESS_MIN);
    m.transmission = saturate(m.transmission);
    const TransparentLight<FULL, UNTESTED> light = { vs.s.position, vs.s.geo_normal, m.normal, v, params().lights };
    const float3 radiance = shade.radiance(vs.block, vs.s, m, vs.tex, light) + m.emission;

    const float nv = saturate(dot(m.normal, v));
    const float fresnel = luminance(fresnel_schlick(specular_f0(m.albedo, m.metallic), nv));
    const float alpha = saturate(m.alpha);
    const float3 trans = (1.0f - alpha) + alpha * m.transmission * (1.0f - fresnel) * m.albedo;
    float3 color = alpha * radiance * globals.exposure;
    // the fog in front of the surface: the image behind was fogged to its own depth, so the in-scatter in front, which
    // the blend dims by trans, is put back (the per-pixel lights' share before d too)
    if (params().fog != 0u)
    {
        const float d = view_depth(vtx.position.z);
        const float2 uv = vtx.position.xy * globals.inv_render_size;
        // past the grid the height fog only (registers; a volume in front of a surface that far is rare)
        float4 fog = fog_at<false>(fog_data(), uv, d);
        // the march's share in front of d (the dense volumes)
        if (FULL != 0 && (fog_data().flags & TAU_FOG_DENSE_MARCH) != 0u)
        {
            const float4 dense = fog_dense_front(fog_data(), uv, d);
            fog = float4(fog.rgb + dense.rgb, fog.a * dense.a);
        }
        const float3 pixel = FULL != 0 ? fog_pixel_lights_front(fog_data(), uv, d) : 0.0f;
        color = color * fog.a + (fog.rgb + pixel) * (1.0f - trans);
    }
    TransparentOut o;
    o.color = float4(all(isfinite(color)) ? color : 0.0f, 0.0f);
    o.trans = float4(all(isfinite(trans)) ? trans : 1.0f, 1.0f);
    return o;
}

[shader("fragment")]
[Raster("ms_transparent", "TransparentDual", 1, 0, "Dynamic")]
TransparentOut fs_transparent_plain<let FULL : bool, let UNTESTED : bool>(TransparentInput v, uint id: SV_PrimitiveID)
{ return transparent_main<PlainTransparent, FULL ? 1 : 0, UNTESTED>(v, id); }

[shader("fragment")]
[Raster("ms_transparent", "TransparentDual", 1, 0, "Dynamic")]
TransparentOut fs_transparent<C : IMaterialClass, let FULL : bool, let UNTESTED : bool>(TransparentInput v,
                                                                                       uint id: SV_PrimitiveID)
{ return transparent_main<ClassTransparent<C>, FULL ? 1 : 0, UNTESTED>(v, id); }

[shader("fragment")]
[Raster("ms_transparent", "TransparentDual", 1, 0, "Dynamic")]
TransparentOut fs_transparent_shaded<C : IShadedClass, let FULL : bool, let UNTESTED : bool>(TransparentInput v,
                                                                                             uint id: SV_PrimitiveID)
{ return transparent_main<ShadedTransparent<C>, FULL ? 1 : 0, UNTESTED>(v, id); }
