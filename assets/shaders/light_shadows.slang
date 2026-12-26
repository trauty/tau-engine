// the local lights' shadow atlas (light_shadows.cpp): this frame's faces and the casters geometry_cull.slang's
// light-face mode found for them, one draw per bucket and layer for every face. A cluster's face names the light and
// the tile: projected into the tile within an atlas-wide viewport and clipped to it by clip distances
//   ms_light_shadow (opaque), ms_light_shadow_masked + fs_light_shadow_masked (the class's alpha test); D16, no bias
//   cs_local_shadow_view: TAU_DEBUG_VIEW_LOCAL_SHADOWS, the atlas over the view, its tiles tinted by state
// tau_shadow.slang samples it
import tau_classes;
import tau_meshlet;
import tau_gbuffer;
import tau_shadow;
import tau_color;
import tau_tier;

#include "tau/rhi/shader_shared.h"

struct FaceVertex
{
    float4 position : SV_Position;
    float clip[5] : SV_ClipDistance;
};

struct FaceMaskedVertex
{
    float4 position : SV_Position;
    float clip[5] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
};

// the masked fragment's input: the vertex path adds the cluster (the mesh path's comes as SV_PrimitiveID); last, so
// the shared fields keep their locations in a kernel that drops it
struct FaceMaskedInput
{
    float4 position : SV_Position;
    float clip[5] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

struct FacePrimitive
{
    uint id : SV_PrimitiveID;
};

// the cluster a mesh group draws and its face: false past the bucket's count
bool face_cluster(LightShadowDrawParams* p, uint3 gid, out uint cluster, out Instance* inst, out MeshPart part,
                  out Meshlet m, out LightFace face)
{
    inst = nullptr;
    part = {};
    m = {};
    face = {};
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu, 0u,
                        cluster, e))
    {
        return false;
    }
    inst = (Instance*)globals.instances + (e.x & TAU_LIGHT_FACE_INSTANCE_MASK);
    face = ((LightFace*)p.faces)[e.x >> TAU_LIGHT_FACE_SHIFT];
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    return true;
}

// a caster closer to the light than this (m) casts nothing: the shadow rays stop as far short of it (a light just
// inside a surface still shines)
static const float LIGHT_SKIN = 0.01f;

// the face's tile-local clip position scaled into the atlas; the tile's edges and the skin as clip distances
FaceVertex face_vertex(LightShadowDrawParams* p, Instance* inst, MeshPart part, LightFace face, uint v)
{
    const float3 position = part_position(part, v);
    const Light light = ((Light*)p.lights)[face.light];
    const float4 q = light_face_clip(light, face.face, mul(inst.world, float4(position, 1.0f)));
    const uint tiles_x = globals.light_shadow_tiles_x;
    const float tiles = float(tiles_x);
    const float2 t = float2(float(face.tile % tiles_x), float(face.tile / tiles_x));
    FaceVertex o;
    o.position = float4((q.xy + q.w * (2.0f * t + 1.0f - tiles)) / tiles, q.z, q.w);
    o.clip[0] = q.w - q.x;
    o.clip[1] = q.w + q.x;
    o.clip[2] = q.w - q.y;
    o.clip[3] = q.w + q.y;
    o.clip[4] = q.w - LIGHT_SKIN;
    return o;
}

// opaque casters: position only, no fragment work
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[Raster("ms_light_shadow", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
[VertexFallback("vs_light_shadow")]
void ms_light_shadow(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                     out vertices FaceVertex verts[TAU_MESHLET_MAX_VERTICES],
                     out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES])
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    LightFace face;
    if (!face_cluster(p, gid, cluster, inst, part, m, face))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count) { verts[lane] = face_vertex(p, inst, part, face, meshlet_vertex(part, m, lane)); }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
    }
}

// masked casters: the uv and the cluster for the alpha test
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_light_shadow_masked")]
void ms_light_shadow_masked(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                            out vertices FaceMaskedVertex verts[TAU_MESHLET_MAX_VERTICES],
                            out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                            out primitives FacePrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    LightFace face;
    if (!face_cluster(p, gid, cluster, inst, part, m, face))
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
        const FaceVertex f = face_vertex(p, inst, part, face, v);
        FaceMaskedVertex o;
        o.position = f.position;
        o.clip = f.clip;
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

// the vertex path: a corner of the cluster's triangle slots (tau_meshlet) and its face; false: an empty slot
bool face_corner(LightShadowDrawParams* p, uint vid, out SlotCorner s, out Instance* inst, out MeshPart part,
                 out LightFace face, out uint v)
{
    s = slot_corner(p.clusters, vid);
    inst = (Instance*)globals.instances + (s.entry.x & TAU_LIGHT_FACE_INSTANCE_MASK);
    face = ((LightFace*)p.faces)[s.entry.x >> TAU_LIGHT_FACE_SHIFT];
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    return slot_vertex(part, m, s, v);
}

// an empty slot's corner: outside the clip volume and every tile edge
FaceVertex empty_face_vertex()
{
    FaceVertex o;
    o.position = SLOT_CULLED;
    o.clip = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
    return o;
}

[shader("vertex")]
FaceVertex vs_light_shadow(uint vid: SV_VulkanVertexID)
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    LightFace face;
    uint v;
    if (!face_corner(p, vid, s, inst, part, face, v)) { return empty_face_vertex(); }
    return face_vertex(p, inst, part, face, v);
}

[shader("vertex")]
FaceMaskedInput vs_light_shadow_masked(uint vid: SV_VulkanVertexID)
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    LightFace face;
    uint v;
    const bool filled = face_corner(p, vid, s, inst, part, face, v);
    const FaceVertex f = filled ? face_vertex(p, inst, part, face, v) : empty_face_vertex();
    FaceMaskedInput o;
    o.position = f.position;
    o.clip = f.clip;
    o.uv = filled ? getBufferAs<float2>(part.uvs)[v] : float2(0.0f);
    o.cluster = s.group;
    return o;
}

// the class's alpha test at mip 0, like the traced one (a coarse mip's averaged alpha thins foliage)
[shader("fragment")]
[Raster("ms_light_shadow_masked", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
void fs_light_shadow_masked<C : IMaterialClass>(FaceMaskedInput v, uint cluster: SV_PrimitiveID)
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x & TAU_LIGHT_FACE_INSTANCE_MASK;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, FixedLod(0.0f)) < row.alpha_cutoff) { discard; }
}

// TAU_INSTANCE_CLIPPED casters (any material): their plane (pc.material_buffer: float4 per slot) a sixth clip
// distance, the masked domain by the rays' alpha test (the class is not known here)
struct FaceClippedVertex
{
    float4 position : SV_Position;
    float clip[6] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
};

struct FaceClippedInput
{
    float4 position : SV_Position;
    float clip[6] : SV_ClipDistance;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

FaceClippedVertex face_clipped_vertex(LightShadowDrawParams* p, uint instance, Instance* inst, MeshPart part,
                                      LightFace face, uint v)
{
    const FaceVertex f = face_vertex(p, inst, part, face, v);
    const float3 w = mul(inst.world, float4(part_position(part, v), 1.0f));
    const float4 plane = ((float4*)pc.material_buffer)[instance];
    FaceClippedVertex o;
    o.position = f.position;
    for (uint k = 0; k < 5; k++) { o.clip[k] = f.clip[k]; }
    o.clip[5] = dot(plane.xyz, w) + plane.w;
    o.uv = getBufferAs<float2>(part.uvs)[v];
    return o;
}

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_light_shadow_clipped")]
void ms_light_shadow_clipped(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                             out vertices FaceClippedVertex verts[TAU_MESHLET_MAX_VERTICES],
                             out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                             out primitives FacePrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    LightFace face;
    if (!face_cluster(p, gid, cluster, inst, part, m, face))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint instance = ((uint2*)p.clusters)[cluster].x & TAU_LIGHT_FACE_INSTANCE_MASK;
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        verts[lane] = face_clipped_vertex(p, instance, inst, part, face, meshlet_vertex(part, m, lane));
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

[shader("vertex")]
FaceClippedInput vs_light_shadow_clipped(uint vid: SV_VulkanVertexID)
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    LightFace face;
    uint v;
    FaceClippedInput o;
    o.position = SLOT_CULLED;
    o.clip = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
    o.uv = float2(0.0f);
    if (face_corner(p, vid, s, inst, part, face, v))
    {
        const FaceClippedVertex c =
            face_clipped_vertex(p, s.entry.x & TAU_LIGHT_FACE_INSTANCE_MASK, inst, part, face, v);
        o.position = c.position;
        o.clip = c.clip;
        o.uv = c.uv;
    }
    o.cluster = s.group;
    return o;
}

[shader("fragment")]
[Raster("ms_light_shadow_clipped", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[DepthFormat("D16")]
void fs_light_shadow_clipped(FaceClippedInput v, uint cluster: SV_PrimitiveID)
{
    LightShadowDrawParams* p = (LightShadowDrawParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x & TAU_LIGHT_FACE_INSTANCE_MASK;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (!row_alpha_kept(FixedLod(0.0f), row, v.uv)) { discard; }
}

static const float3 TILE_TINT[5] = {float3(0.15f, 0.15f, 0.15f), float3(1.0f, 1.0f, 1.0f), float3(1.0f, 0.85f, 0.2f),
                                    float3(1.0f, 0.3f, 0.25f), float3(0.35f, 0.55f, 1.0f)};

// TAU_DEBUG_VIEW_LOCAL_SHADOWS: the atlas fitted into the view, near casters bright, each tile tinted by its state
// (dark free, white current, yellow pending, red drawn this frame, blue fading), tile edges dark
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_local_shadow_view(uint3 tid: SV_DispatchThreadID)
{
    const LocalShadowViewParams p = getBufferAs<LocalShadowViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const float side = float(min(size.x, size.y));
    const float2 origin = (float2(size) - side) * 0.5f;
    const float2 uv = (float2(tid.xy) + 0.5f - origin) / side;
    float3 c = 0.0f;
    if (globals.light_shadow_atlas != TAU_BINDLESS_NONE && all(uv >= 0.0f) && all(uv < 1.0f))
    {
        Texture2D atlas = getTexture(globals.light_shadow_atlas);
        uint2 res;
        atlas.GetDimensions(res.x, res.y);
        const uint2 texel = min(uint2(uv * float2(res)), res - 1u);
        const float d = atlas.Load(int3(texel, 0)).r;
        const uint tile_side = globals.light_shadow_tile;
        const uint2 tile = texel / tile_side;
        const uint state = ((uint*)p.states)[tile.y * p.tiles + tile.x];
        const float edge = any(texel % tile_side == 0u) ? 0.3f : 1.0f;
        c = TILE_TINT[min(state, 4u)] * (0.15f + 0.85f * sqrt(saturate(1.0f - d))) * edge;
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}
