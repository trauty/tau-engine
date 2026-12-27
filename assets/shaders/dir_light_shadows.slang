// the directional light cascades (dir_light_shadows.cpp fits them), per cascade drawn: geometry_cull.slang in cascade
// mode, then its casters into its tile of the atlas. depth 0 is towards the directional light; tau_shadow.slang
// samples them
import tau_classes;
import tau_cull;
import tau_meshlet;
import tau_gbuffer;
import tau_shadow;
import tau_sway;
import tau_view;
import tau_color;
import tau_regions;
import tau_tier;

#include "tau/rhi/shader_shared.h"

struct ShadowVertex
{
    float4 position : SV_Position;
};

struct ShadowMaskedVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

// the masked fragment's input: the vertex path adds the cluster (the mesh path's comes as SV_PrimitiveID); last, so
// the shared fields keep their locations in a kernel that drops it
struct ShadowMaskedInput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

struct ShadowPrimitive
{
    uint id : SV_PrimitiveID;
};

// the cluster a mesh group draws: false past the bucket's count
bool shadow_cluster(VisParams* p, uint3 gid, out uint cluster, out Instance* inst, out MeshPart part, out Meshlet m)
{
    inst = nullptr;
    part = {};
    m = {};
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu, 0u,
                        cluster, e))
    {
        return false;
    }
    inst = (Instance*)globals.instances + e.x;
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    return true;
}

float4 shadow_position(VisParams* p, Instance* inst, MeshPart part, uint v)
{
    const float4x4 vp = ((DirLightCascades*)globals.dir_light_cascades).cascades[p.cascade].view_proj;
    return mul(vp, float4(instance_vertex(inst, part_position(part, v)), 1.0f));
}

// opaque casters: position only, no fragment work
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[Raster("ms_shadow", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
[VertexFallback("vs_shadow")]
void ms_shadow(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
               out vertices ShadowVertex verts[TAU_MESHLET_MAX_VERTICES],
               out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        ShadowVertex o;
        o.position = shadow_position(p, inst, part, meshlet_vertex(part, m, lane));
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
    }
}

// masked casters: the uv and the cluster for the alpha test
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_shadow_masked")]
void ms_shadow_masked(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                      out vertices ShadowMaskedVertex verts[TAU_MESHLET_MAX_VERTICES],
                      out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                      out primitives ShadowPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        ShadowMaskedVertex o;
        o.position = shadow_position(p, inst, part, v);
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

// the vertex path: a corner of the cluster's triangle slots (tau_meshlet); false: an empty slot
bool shadow_corner(VisParams* p, uint vid, out SlotCorner s, out Instance* inst, out MeshPart part, out uint v)
{
    s = slot_corner(p.clusters, vid);
    inst = (Instance*)globals.instances + s.entry.x;
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    return slot_vertex(part, m, s, v);
}

[shader("vertex")]
ShadowVertex vs_shadow(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    ShadowVertex o;
    o.position = SLOT_CULLED;
    if (shadow_corner(p, vid, s, inst, part, v)) { o.position = shadow_position(p, inst, part, v); }
    return o;
}

[shader("vertex")]
ShadowMaskedInput vs_shadow_masked(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    const bool filled = shadow_corner(p, vid, s, inst, part, v);
    ShadowMaskedInput o;
    o.position = SLOT_CULLED;
    o.uv = float2(0.0f);
    o.cluster = s.group;
    if (filled)
    {
        o.position = shadow_position(p, inst, part, v);
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

// the class's alpha test at mip 0, like the traced one: a shadow texel spans many texels, a coarse mip's averaged alpha
// drops below the cutoff and thins foliage
[shader("fragment")]
[Raster("ms_shadow_masked", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
void fs_shadow_masked<C : IMaterialClass>(ShadowMaskedInput v, uint cluster: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, FixedLod(0.0f)) < row.alpha_cutoff) { discard; }
}

// TAU_INSTANCE_CLIPPED casters (any material): their plane (pc.material_buffer: float4 per slot) as a clip distance,
// the masked domain by the rays' alpha test (the class is not known here)
struct ShadowClippedVertex
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
};

struct ShadowClippedInput
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

ShadowClippedVertex shadow_clipped_vertex(VisParams* p, uint instance, Instance* inst, MeshPart part, uint v)
{
    const float3 w = instance_vertex(inst, part_position(part, v));
    const float4 plane = ((float4*)pc.material_buffer)[instance];
    ShadowClippedVertex o;
    o.position = mul(((DirLightCascades*)globals.dir_light_cascades).cascades[p.cascade].view_proj, float4(w, 1.0f));
    o.clip = dot(plane.xyz, w) + plane.w;
    o.uv = getBufferAs<float2>(part.uvs)[v];
    return o;
}

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_shadow_clipped")]
void ms_shadow_clipped(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                       out vertices ShadowClippedVertex verts[TAU_MESHLET_MAX_VERTICES],
                       out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                       out primitives ShadowPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint instance = ((uint2*)p.clusters)[cluster].x;
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count) { verts[lane] = shadow_clipped_vertex(p, instance, inst, part, meshlet_vertex(part, m, lane)); }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

[shader("vertex")]
ShadowClippedInput vs_shadow_clipped(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    const bool filled = shadow_corner(p, vid, s, inst, part, v);
    ShadowClippedInput o;
    o.position = SLOT_CULLED;
    o.clip = 1.0f;
    o.uv = float2(0.0f);
    o.cluster = s.group;
    if (filled)
    {
        const ShadowClippedVertex c = shadow_clipped_vertex(p, s.entry.x, inst, part, v);
        o.position = c.position;
        o.clip = c.clip;
        o.uv = c.uv;
    }
    return o;
}

[shader("fragment")]
[Raster("ms_shadow_clipped", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
void fs_shadow_clipped(ShadowClippedInput v, uint cluster: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (!row_alpha_kept(FixedLod(0.0f), row, v.uv)) { discard; }
}

static const float3 CASCADE_TINT[4] = {float3(0.95f, 0.25f, 0.2f), float3(0.25f, 0.85f, 0.3f),
                                       float3(0.25f, 0.45f, 0.95f), float3(0.95f, 0.85f, 0.2f)};

// TAU_DEBUG_VIEW_SHADOW_CASCADES: the cascade each pixel reads (grey: none, a ray), its texels as a checker, over the
// shaded normal; a region pixel in its world with the cascades it reads, alpha its region id (0: the view's own)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_cascade_view(uint3 tid: SV_DispatchThreadID)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const RegionFrame f = region_frame(tid.xy);
        const float3 pos = f.point(world_pos(uv, d));
        const float4 nrm = getStorageImage(p.normal)[tid.xy];
        const float3 ng = f.dir(oct_decode(nrm.zw));
        const float shade = 0.35f + 0.65f * saturate(dot(f.dir(oct_decode(nrm.xy)), globals.dir_light_direction.xyz));
        const DirLightMaps maps = region_dir_light_maps(f.region);
        float share;
        const int ci = dir_light_cascade_at(maps, pos, share);
        if (ci < 0) { c = 0.25f * shade; }
        else
        {
            const int2 texel = int2(floor(cascade_point((DirLightCascades*)maps.cascades(), uint(ci), pos, 0.0f).tc));
            const float checker = ((texel.x + texel.y) & 1) != 0 ? 1.0f : 0.8f;
            c = CASCADE_TINT[ci % 4] * shade * checker;
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), float(pixel_region(tid.xy)));
}
