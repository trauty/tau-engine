// the visibility buffer: depth and, per pixel, `visible cluster << 7 | triangle`; a mesh shader workgroup per visible
// cluster of one bucket (pc.custom_data = bucket | phase << 8), no material work besides the masked alpha test
import tau_classes;
import tau_meshlet;

#include "tau/rhi/shader_shared.h"

struct VisVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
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
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_vis(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID, out vertices VisVertex verts[64],
            out indices uint3 tris[124], out primitives VisPrimitive prims[124])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint bucket = pc.custom_data & 0xFFu;
    const uint phase = pc.custom_data >> 8;
    uint* cc = (uint*)p.counters;
    const CullBucket b = ((CullBucket*)p.buckets)[bucket];
    const uint start = phase == 0u ? 0u : min(cc[TAU_CC_VISIBLE + bucket], b.capacity);
    const uint count = min(cc[TAU_CC_VISIBLE + phase * TAU_CULL_BUCKETS + bucket], b.capacity - start);
    const uint index = gid.y * p.mesh_groups_x + gid.x;
    if (index >= count)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    const uint cluster = b.offset + start + index;
    const uint2 e = ((uint2*)p.clusters)[cluster];
    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);

    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        float* positions = (float*)part.positions;
        const float3 position = float3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
        VisVertex o;
        o.position = mul(globals.view_proj, float4(mul(inst.world, float4(position, 1.0f)), 1.0f));
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += 64)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster << TAU_MESHLET_TRIANGLE_BITS | t;
    }
}

[shader("fragment")]
[Raster("ms_vis", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis(VisVertex v, uint id: SV_PrimitiveID)
{
    VisOut o;
    o.id = id;
    return o;
}

// masked: the class's alpha test; the material from the cluster's instance
[shader("fragment")]
[Raster("ms_vis", "Opaque", 1, 1, "Dynamic")]
VisOut fs_vis_masked<C : IMaterialClass>(VisVertex v, uint id: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, ImplicitLod()) < row.alpha_cutoff) { discard; }
    VisOut o;
    o.id = id;
    return o;
}
