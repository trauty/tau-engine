// meshlets: up to 64 vertices / 124 triangles of one LOD level of a part (mesh_format.h)
// a visibility id names triangle t of meshlet m as m << TAU_MESHLET_TRIANGLE_BITS | t; a BLAS holds level 0's
// triangles in meshlet order, primitive_meshlets maps them back
module tau_meshlet;

__exported import tau_globals;

#include "tau/rhi/shader_shared.h"

public Meshlet part_meshlet(MeshPart part, uint lod, uint index)
{ return ((Meshlet*)part.meshlets)[part.lods[lod].first_meshlet + index]; }

public uint meshlet_vertex_count(Meshlet m) { return m.counts & 0xFFu; }
public uint meshlet_triangle_count(Meshlet m) { return (m.counts >> 8) & 0xFFu; }

// triangle t's three vertices inside the meshlet (0..63)
public uint3 meshlet_local_triangle(MeshPart part, Meshlet m, uint t)
{
    // a part's run is 4-aligned: the triangle's 3 bytes span at most two words
    const uint b = m.triangle_offset + t * 3u;
    uint* words = (uint*)(part.meshlet_triangles + uint64_t(b & ~3u));
    const uint s = (b & 3u) * 8u;
    uint bits = words[0] >> s;
    if (s > 8u) { bits |= words[1] << (32u - s); }
    return uint3(bits & 0xFFu, (bits >> 8) & 0xFFu, (bits >> 16) & 0xFFu);
}

// a meshlet vertex as a part-local vertex
public uint meshlet_vertex(MeshPart part, Meshlet m, uint local)
{ return ((uint*)part.meshlet_vertices)[m.vertex_offset + local]; }

// triangle t's three part-local vertices
public uint3 meshlet_triangle(MeshPart part, Meshlet m, uint t)
{
    const uint3 local = meshlet_local_triangle(part, m, t);
    return uint3(meshlet_vertex(part, m, local.x), meshlet_vertex(part, m, local.y), meshlet_vertex(part, m, local.z));
}

// a level-0 triangle by its BLAS primitive index: the u16 table names its meshlet
public uint3 primitive_triangle(MeshPart part, uint prim)
{
    const uint word = ((uint*)part.primitive_meshlets)[prim >> 1];
    const uint index = (prim & 1u) != 0u ? word >> 16 : word & 0xFFFFu;
    const Meshlet m = part_meshlet(part, 0, index);
    return meshlet_triangle(part, m, prim - m.triangle_offset / 3u);
}

public float3 part_position(MeshPart part, uint v)
{
    float* p = (float*)part.positions;
    return float3(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
}

// a mesh workgroup's cluster: entry gid of bucket's visible list in phase 0, or in phase 1 (behind phase 0's
// entries); entry: the cluster's (instance word, meshlet word); false past the list's end
public bool bucket_cluster(uint64_t counters, uint64_t buckets, uint64_t clusters, uint groups_x, uint3 gid,
                           uint bucket, uint phase, out uint cluster, out uint2 entry)
{
    uint* cc = (uint*)counters;
    const CullBucket b = ((CullBucket*)buckets)[bucket];
    const uint start = phase == 0u ? 0u : min(cc[TAU_CC_VISIBLE + bucket], b.capacity);
    const uint count = min(cc[TAU_CC_VISIBLE + phase * TAU_CULL_BUCKETS + bucket], b.capacity - start);
    const uint index = gid.y * groups_x + gid.x;
    cluster = b.offset + start + index;
    entry = uint2(0u);
    if (index >= count) { return false; }
    entry = ((uint2*)clusters)[cluster];
    return true;
}

// the vertex path (no mesh shaders): a [VertexFallback] entry draws TAU_MESHLET_SLOT_VERTICES vertices per mesh
// workgroup; vertex vid is corner vid % 3 of triangle slot (vid / 3) % 128 of group vid / 384
public struct SlotCorner
{
    // the mesh workgroup's x: a cluster of the bucket's list (slot_corner)
    public uint group;
    public uint triangle;
    public uint corner;
    // slot_corner: the cluster's (instance word, meshlet word)
    public uint2 entry;
};

// a pipelines::draw_groups draw (the mesh workgroup's y: the instance)
public SlotCorner group_corner(uint vid)
{
    SlotCorner s;
    s.group = vid / TAU_MESHLET_SLOT_VERTICES;
    const uint k = vid - s.group * TAU_MESHLET_SLOT_VERTICES;
    s.triangle = k / 3u;
    s.corner = k - s.triangle * 3u;
    s.entry = uint2(0u);
    return s;
}

// a bucket's draw: its list's clusters from the list's first (the draw's first vertex)
public SlotCorner slot_corner(uint64_t clusters, uint vid)
{
    SlotCorner s = group_corner(vid);
    s.entry = ((uint2*)clusters)[s.group];
    return s;
}

// the corner's part-local vertex; false: a slot past the meshlet's triangles
public bool slot_vertex(MeshPart part, Meshlet m, SlotCorner s, out uint v)
{
    v = 0u;
    if (s.triangle >= meshlet_triangle_count(m)) { return false; }
    v = meshlet_vertex(part, m, meshlet_local_triangle(part, m, s.triangle)[s.corner]);
    return true;
}

// an empty slot's corners: outside the clip volume, its triangle is dropped
public static const float4 SLOT_CULLED = float4(2.0f, 2.0f, 0.0f, 1.0f);
