// the visibility buffer: depth and, per pixel, `visible cluster << 7 | triangle`; a mesh shader workgroup per visible
// cluster of one bucket (pc.custom_data = bucket | phase << 8), no material work besides the masked alpha test;
// without mesh shaders vs_vis draws each cluster's triangle slots (tau_meshlet). The clipped bucket's kernels
// (TAU_CULL_KIND_CLIPPED) clip at each instance's plane (pc.material_buffer: float4 per slot)
import tau_classes;
import tau_meshlet;
import tau_tier;

#include "tau/rhi/shader_shared.h"

struct VisVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

// the fragments' input: the vertex path adds the id (the mesh path's comes as SV_PrimitiveID); last, so the shared
// fields keep their locations in a kernel that drops it
struct VisInput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint id : TEXCOORD1;
};

struct VisPrimitive
{
    uint id : SV_PrimitiveID;
};

[RenderTargetsConfig]
struct VisOut
{
    [RenderTarget("R32_UINT")]
    uint id : SV_Target0;
};

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_vis")]
void ms_vis(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
            out vertices VisVertex verts[TAU_MESHLET_MAX_VERTICES],
            out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
            out primitives VisPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu,
                        pc.custom_data >> 8, cluster, e))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);

    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        const float3 position = part_position(part, v);
        VisVertex o;
        o.position = mul(globals.view_proj, float4(mul(inst.world, float4(position, 1.0f)), 1.0f));
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster << TAU_MESHLET_TRIANGLE_BITS | t;
    }
}

[shader("vertex")]
VisInput vs_vis(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const SlotCorner s = slot_corner(p.clusters, vid);
    Instance* inst = (Instance*)globals.instances + s.entry.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    VisInput o;
    o.position = SLOT_CULLED;
    o.uv = float2(0.0f);
    o.id = s.group << TAU_MESHLET_TRIANGLE_BITS | s.triangle;
    uint v;
    if (slot_vertex(part, m, s, v))
    {
        const float3 position = part_position(part, v);
        o.position = mul(globals.view_proj, float4(mul(inst.world, float4(position, 1.0f)), 1.0f));
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

[shader("fragment")]
[Raster("ms_vis", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis(VisInput v, uint id: SV_PrimitiveID)
{
    VisOut o;
    o.id = TAU_VERTEX_RASTER ? v.id : id;
    return o;
}

// masked: the class's alpha test; the material from the cluster's instance
[shader("fragment")]
[Raster("ms_vis", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_masked<C : IMaterialClass>(VisInput v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    // the id read after the list's address, as before the vertex path
    const uint instance = ((uint2*)p.clusters)[(TAU_VERTEX_RASTER ? v.id : id) >> TAU_MESHLET_TRIANGLE_BITS].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, ImplicitLod()) < row.alpha_cutoff) { discard; }
    VisOut o;
    o.id = TAU_VERTEX_RASTER ? v.id : id;
    return o;
}

// a region's prepass (regions.h): clipped at the exit (VisParams.clip, world) and kept to the region's pixels, its
// clusters in the view's array after the view's own
struct VisRegionVertex
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
};

struct VisRegionInput
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
    nointerpolation uint id : TEXCOORD1;
};

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_vis_region")]
void ms_vis_region(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                   out vertices VisRegionVertex verts[TAU_MESHLET_MAX_VERTICES],
                   out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                   out primitives VisPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu,
                        pc.custom_data >> 8, cluster, e))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);

    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        VisRegionVertex o;
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip = dot(p.clip.xyz, w) + p.clip.w;
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster << TAU_MESHLET_TRIANGLE_BITS | t;
    }
}

[shader("vertex")]
VisRegionInput vs_vis_region(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const SlotCorner s = slot_corner(p.clusters, vid);
    Instance* inst = (Instance*)globals.instances + s.entry.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    VisRegionInput o;
    o.position = SLOT_CULLED;
    o.clip = 1.0f;
    o.uv = float2(0.0f);
    o.id = s.group << TAU_MESHLET_TRIANGLE_BITS | s.triangle;
    uint v;
    if (slot_vertex(part, m, s, v))
    {
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip = dot(p.clip.xyz, w) + p.clip.w;
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

// another region's pixel, or the view's own
bool outside_region(VisParams* p, float4 position)
{ return getStorageImageUint(p.region_ids)[uint2(position.xy)] != p.region; }

[shader("fragment")]
[Raster("ms_vis_region", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_region(VisRegionInput v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    if (outside_region(p, v.position)) { discard; }
    VisOut o;
    o.id = TAU_VERTEX_RASTER ? v.id : id;
    return o;
}

[shader("fragment")]
[Raster("ms_vis_region", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_masked_region<C : IMaterialClass>(VisRegionInput v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    if (outside_region(p, v.position)) { discard; }
    const uint instance = ((uint2*)p.clusters)[(TAU_VERTEX_RASTER ? v.id : id) >> TAU_MESHLET_TRIANGLE_BITS].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, ImplicitLod()) < row.alpha_cutoff) { discard; }
    VisOut o;
    o.id = TAU_VERTEX_RASTER ? v.id : id;
    return o;
}

// TAU_INSTANCE_CLIPPED instances (any material, the masked domain by the rays' alpha test: the class is not known
// here): their plane at pc.material_buffer as a clip distance; a region's adds its exit
float instance_clip(uint instance, float3 w)
{
    const float4 plane = ((float4*)pc.material_buffer)[instance];
    return dot(plane.xyz, w) + plane.w;
}

bool clipped_alpha_kept(VisParams* p, uint name, float2 uv)
{
    const uint instance = ((uint2*)p.clusters)[name >> TAU_MESHLET_TRIANGLE_BITS].x;
    Instance* inst = (Instance*)globals.instances + instance;
    return row_alpha_kept(ImplicitLod(), getBufferAs<MaterialRow>(globals.material_rows)[inst.material], uv);
}

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_vis_clipped")]
void ms_vis_clipped(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                    out vertices VisRegionVertex verts[TAU_MESHLET_MAX_VERTICES],
                    out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                    out primitives VisPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu,
                        pc.custom_data >> 8, cluster, e))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);

    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        VisRegionVertex o;
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip = instance_clip(e.x, w);
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster << TAU_MESHLET_TRIANGLE_BITS | t;
    }
}

[shader("vertex")]
VisRegionInput vs_vis_clipped(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const SlotCorner s = slot_corner(p.clusters, vid);
    Instance* inst = (Instance*)globals.instances + s.entry.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    VisRegionInput o;
    o.position = SLOT_CULLED;
    o.clip = 1.0f;
    o.uv = float2(0.0f);
    o.id = s.group << TAU_MESHLET_TRIANGLE_BITS | s.triangle;
    uint v;
    if (slot_vertex(part, m, s, v))
    {
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip = instance_clip(s.entry.x, w);
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

[shader("fragment")]
[Raster("ms_vis_clipped", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_clipped(VisRegionInput v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint name = TAU_VERTEX_RASTER ? v.id : id;
    if (!clipped_alpha_kept(p, name, v.uv)) { discard; }
    VisOut o;
    o.id = name;
    return o;
}

// a region's: [0] its exit, [1] the instance's plane
struct VisClippedRegionVertex
{
    float4 position : SV_Position;
    float clip[2] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
};

struct VisClippedRegionInput
{
    float4 position : SV_Position;
    float clip[2] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
    nointerpolation uint id : TEXCOORD1;
};

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_vis_clipped_region")]
void ms_vis_clipped_region(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                           out vertices VisClippedRegionVertex verts[TAU_MESHLET_MAX_VERTICES],
                           out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                           out primitives VisPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu,
                        pc.custom_data >> 8, cluster, e))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);

    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        VisClippedRegionVertex o;
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip[0] = dot(p.clip.xyz, w) + p.clip.w;
        o.clip[1] = instance_clip(e.x, w);
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster << TAU_MESHLET_TRIANGLE_BITS | t;
    }
}

[shader("vertex")]
VisClippedRegionInput vs_vis_clipped_region(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const SlotCorner s = slot_corner(p.clusters, vid);
    Instance* inst = (Instance*)globals.instances + s.entry.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    VisClippedRegionInput o;
    o.position = SLOT_CULLED;
    o.clip = { 1.0f, 1.0f };
    o.uv = float2(0.0f);
    o.id = s.group << TAU_MESHLET_TRIANGLE_BITS | s.triangle;
    uint v;
    if (slot_vertex(part, m, s, v))
    {
        const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip[0] = dot(p.clip.xyz, w) + p.clip.w;
        o.clip[1] = instance_clip(s.entry.x, w);
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

[shader("fragment")]
[Raster("ms_vis_clipped_region", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_clipped_region(VisClippedRegionInput v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    if (outside_region(p, v.position)) { discard; }
    const uint name = TAU_VERTEX_RASTER ? v.id : id;
    if (!clipped_alpha_kept(p, name, v.uv)) { discard; }
    VisOut o;
    o.id = name;
    return o;
}
