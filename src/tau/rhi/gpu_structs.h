#pragma once

// GPU records for C++ and Slang
// Slang: included only by tau_gpu.slang (a second include = distinct types)
// scalar layout: equal sizes on both sides pin the offsets
// row-major, shaders write mul(M, v)

#ifdef __cplusplus
    #include "tau/math.h"

    #include <cstdint>

namespace tau::gpu
{
    using uint = u32_t;
    using float2 = vec2;
    struct uint2
    {
        u32_t x = 0;
        u32_t y = 0;
    };
    using float3 = vec3;
    using float4 = vec4;
    using float3x4 = mat3x4;

    struct alignas(16) float4x4
    {
        vec4 rows[4];

        float4x4() = default;
        float4x4(const mat4& m)
        {
            for (int r = 0; r < 4; r++) { rows[r] = {m[0][r], m[1][r], m[2][r], m[3][r]}; }
        }
    };
#endif

    struct PushConstants
    {
        uint64_t object_buffer;
        uint64_t material_buffer;
        uint custom_data;
        uint texture_id;
    };

    struct GlobalData
    {
        float4x4 view;
        float4x4 projection;
        float4x4 view_proj;
        // last frame's view_proj of the same view (this frame's on its first)
        float4x4 prev_view_proj;
        float4 camera_pos;
        float4 frustum_planes[6];
        // camera relative: world position = camera_pos + mul(inv_view_proj_rel, clip) projected, precision kept
        // far from the world origin
        float4x4 inv_view_proj_rel;

        // the world's scene, 0 when none (tlas: nothing built)
        uint64_t tlas;
        uint64_t instances;     // Instance per instance slot
        uint64_t mesh_parts;    // MeshPart per part slot
        uint64_t material_rows; // MaterialRow per row
        uint64_t material_heap; // parameter blocks, MaterialRow.data bytes in

        float time;
        uint debug_view;
        // subpixel offsets in pixels, zero without TAA
        float2 jitter;
        float2 prev_jitter;
        uint2 render_size;
        float2 inv_render_size;
    };

    struct OverlayItem
    {
        float4x4 model;
        float4 color;
        uint64_t vertices; // lines: OverlayLine per segment
        uint part;         // mesh: the part slot, drawn from its level-0 meshlets
        uint _pad;
        uint mode; // 0 mesh, 1 lines
        float line_width;
        float2 viewport_size;
    };

    struct OverlayLine
    {
        float4 a;
        float4 b;
        float4 color;
    };

    // one level of a part's chain: a run of its meshlets; level 0 is what rays see
    struct MeshLod
    {
        uint first_meshlet;
        uint meshlet_count;
        uint triangle_count;
        float error; // simplification error in mesh units
    };

    // up to 64 vertices and 124 triangles (mesh_format.h mesh_meshlet_t)
    struct Meshlet
    {
        float3 center; // bounding sphere, part space
        float radius;
        uint cone;            // s8 axis xyz, s8 cutoff
        uint vertex_offset;   // into the part's meshlet vertices
        uint triangle_offset; // bytes into the part's meshlet triangles (/ 3: its first triangle)
        uint counts;          // vertex count | triangle count << 8
    };

    // a mesh part (a submesh or a chunk of one), indexed by part slot; addresses into its mesh's buffer
    struct MeshPart
    {
        uint64_t positions;          // f32 x3 per vertex
        uint64_t normals;            // f32 x3
        uint64_t uvs;                // f32 x2
        uint64_t tangents;           // f32 x4, zero: none
        uint64_t meshlets;           // Meshlet, every level's run in lods
        uint64_t meshlet_vertices;   // u32 part-local vertex
        uint64_t meshlet_triangles;  // u8 x3 per triangle
        uint64_t primitive_meshlets; // u16 per level-0 triangle (BLAS primitive): its meshlet
        uint vertex_count;
        uint lod_count;
        MeshLod lods[8];
        float3 aabb_min;
        float _pad0;
        float3 aabb_max;
        float _pad1;
        float2 _pad2;
        float4 bounds; // xyz local centre, w radius
    };

    // a mesh part of an entity, indexed by instance slot (the TLAS's custom index)
    struct Instance
    {
        float3x4 world;      // object -> world, rows
        float3x4 normal;     // inverse transpose of world, rows
        float3x4 prev_world; // last frame's world (motion vectors)
        uint part;           // mesh part slot
        uint material;       // material row
        uint flags;          // TAU_INSTANCE_*
        uint prev_vertex_offset;
    };

    // a point / spot / area light, indexed by light slot; the sun is not one
    struct Light
    {
        float3 position;
        float range;
        float3 color;     // colour x intensity (candela for point / spot, nits for area lights)
        uint flags;       // TAU_LIGHT_*
        float3 direction; // spot axis, rect normal (its emitting side), tube axis
        float spot_scale; // spot: saturate(cos * scale + offset)^2; area lights: the emitting area (m^2)
        float spot_offset;
        float radius;
        uint shadow_tile; // TAU_LIGHT_SHADOW_NONE
        float shadow_fade;
    };

    // an area light's extent, beside its Light at the same slot
    struct LightShape
    {
        float3 axis;       // rect: half the width along an edge; tube: half the length
        float half_height; // rect: half the height; tube: its radius
    };

    // a material asset's row (Part 4 extends it)
    struct MaterialRow
    {
        uint flags; // TAU_MATERIAL_DOMAIN_*
        float alpha_cutoff;
        uint material_class; // index in the project's class list
        uint data;           // the parameter block, bytes into GlobalData.material_heap
    };

    // ray_view.slang's parameters, by address in PushConstants.object_buffer
    struct RayViewParams
    {
        uint color;    // storage image the view draws into
        uint hits;     // storage image: t, geometric normal facing the ray; t = -1 on a miss
        uint instance; // storage image: the hit's instance slot, ~0 on a miss
        uint view;     // TAU_DEBUG_VIEW_RAY_*
    };

    // blas_input.slang's parameters: one part's level-0 meshlets expanded into a BLAS's u32 index input, in meshlet
    // order
    struct BlasInputParams
    {
        uint64_t part;    // its MeshPart record
        uint64_t indices; // 3 x u32 per level-0 triangle
    };

    // skin.slang's parameters for one deformed copy, by address in PushConstants.object_buffer; one thread per vertex
    struct SkinParams
    {
        uint64_t positions; // the mesh's rest pose, f32 x3 per vertex
        uint64_t normals;   // f32 x3
        uint64_t tangents;  // f32 x4, w = 0: none
        uint64_t skin;      // joints u16 x4 + weights unorm16 x4 per vertex, 0: morph targets only
        uint64_t morphs;    // per target: position deltas f32 x3 per vertex, then normal deltas; 0: none
        uint64_t weights;   // f32 per morph target
        uint64_t palette;   // float4 rows x3 per joint: mesh space joint matrices
        uint64_t copy;      // positions, previous positions, normals (f32 x3 each), tangents (f32 x4) at tangents_at
        uint vertex_count;
        uint target_count;
        uint flags;       // TAU_SKIN_*
        uint tangents_at; // bytes into the copy, 16 aligned
    };

#define TAU_GPU_STRUCT_SIZES(X)                                                                                        \
    X(PushConstants, 24)                                                                                               \
    X(GlobalData, 512)                                                                                                 \
    X(OverlayItem, 112)                                                                                                \
    X(OverlayLine, 48)                                                                                                 \
    X(MeshLod, 16)                                                                                                     \
    X(Meshlet, 32)                                                                                                     \
    X(BlasInputParams, 16)                                                                                             \
    X(MeshPart, 256)                                                                                                   \
    X(Instance, 160)                                                                                                   \
    X(Light, 64)                                                                                                       \
    X(LightShape, 16)                                                                                                  \
    X(MaterialRow, 16)                                                                                                 \
    X(RayViewParams, 16)                                                                                               \
    X(SkinParams, 80)

#ifdef __cplusplus
    #define TAU_GPU_SIZE_CHECK(T, n)                                                                                   \
        static_assert(sizeof(T) == n, #T " is not " #n " bytes: C++ padding or a changed record, see gpu_structs.h");
    TAU_GPU_STRUCT_SIZES(TAU_GPU_SIZE_CHECK)
    #undef TAU_GPU_SIZE_CHECK
} // namespace tau::gpu
#endif