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

    // indexed like CullData
    struct ObjectData
    {
        float4x4 model_matrix;
        float4x4 normal_matrix;
        uint64_t vertex_buffer;
        uint64_t index_buffer;
        uint material_offset;
        uint entity;
        uint _pad1;
        uint _pad2;
    };

    struct CullData
    {
        float4 bounding_sphere; // xyz = world centre, w = radius
        uint index_count;
        uint pipeline_index;
        uint flags;           // bit0 = shadow caster
        uint draw_bin_offset; // pipeline's first indirect slot
    };

    // cascade or punctual tile, split_far cascades only
    struct ShadowTile
    {
        float4x4 view_proj;
        float4 uv_offset_scale; // xy = atlas uv offset, zw = atlas uv scale
        float texel_world_size; // world units, scales the normal offset
        float normal_bias;      // in shadow texels
        float depth_bias;       // in light space ndc depth
        float split_far;        // view distance where the cascade ends
    };

    struct DirectionalLight
    {
        float4 direction_intensity; // xyz = dir, w = intensity
        float4 color;               // xyz = color, w = padding
    };

    struct PointLight
    {
        float4 position_radius; // xyz = pos, w = radius
        float4 color_intensity; // xyz = color, w = intensity
        float4 shadow_params;   // x = punctual tile, < 0 none
    };

    struct SpotLight
    {
        float4 position_range;      // xyz = pos, w = range
        float4 direction_intensity; // xyz = dir, w = intensity
        float4 color_inner_cos;     // xyz = color, w = inner_cosine
        float4 outer_cos;           // x = outer_cosine, yzw = padding
        float4 shadow_params;       // x = punctual tile, < 0 none
    };

    struct GlobalData
    {
        float4x4 view;
        float4x4 projection;
        float4x4 view_proj;
        float4 camera_pos;
        float4 frustum_planes[6];
        float4x4 inv_view_proj;

        uint64_t dir_light_buffer;
        uint64_t point_light_buffer;
        uint64_t spot_light_buffer;
        uint64_t cluster_counts_buffer;  // one uint per cluster
        uint64_t cluster_indices_buffer; // TAU_MAX_LIGHTS_PER_CLUSTER uints per cluster
        uint64_t shadow_cascade_buffer;

        float time;
        uint dir_light_count;
        uint point_light_count;
        uint spot_light_count;
        uint object_count;
        uint active_pipeline_count;
        uint cull_flags; // bit0 = shadow only view

        uint debug_view;

        uint shadow_atlas_id; // bindless id of the cascade atlas
        uint shadow_cascade_count;
        float shadow_fade_start; // view distance, fade start
        float shadow_fade_end;   // fade end

        float cluster_z_near;
        float cluster_z_far;
        uint cluster_tiles_x;
        uint cluster_tiles_y;

        uint64_t punctual_shadow_buffer;
        uint punctual_shadow_atlas_id;
        uint punctual_shadow_count;

        // the world's scene, 0 when none (tlas: no ray queries, or nothing built)
        uint64_t tlas;
        uint64_t instances;     // Instance per instance slot
        uint64_t mesh_parts;    // MeshPart per part slot
        uint64_t material_rows; // MaterialRow per row
    };

    struct OverlayItem
    {
        float4x4 model;
        float4 color;
        uint64_t vertices;
        uint64_t indices;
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

    // one level of a part's chain, indices part-local; level 0 is what rays see
    struct MeshLod
    {
        uint first_index;
        uint index_count;
        float error; // simplification error in mesh units
        uint _pad;
    };

    // a mesh part (a submesh or a chunk of one), indexed by part slot; addresses into its mesh's buffer
    struct MeshPart
    {
        uint64_t positions; // f32 x3 per vertex
        uint64_t normals;   // f32 x3
        uint64_t uvs;       // f32 x2
        uint64_t tangents;  // f32 x4, zero: none
        uint64_t indices;   // u32, part-local
        uint vertex_count;
        uint lod_count;
        MeshLod lods[8];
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
        uint flags; // TAU_MATERIAL_*
        float alpha_cutoff;
        uint _pad0;
        uint _pad1;
    };

    // ray_view.slang's parameters, by address in PushConstants.object_buffer
    struct RayViewParams
    {
        uint color;    // storage image the view draws into
        uint hits;     // storage image: t, geometric normal facing the ray; t = -1 on a miss
        uint masked;   // storage image: 1 where the hit's material is alpha masked
        uint view;     // TAU_DEBUG_VIEW_RAY_*
        uint instance; // storage image: the hit's instance slot, ~0 on a miss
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
    X(ObjectData, 160)                                                                                                 \
    X(CullData, 32)                                                                                                    \
    X(ShadowTile, 96)                                                                                                  \
    X(DirectionalLight, 32)                                                                                            \
    X(PointLight, 48)                                                                                                  \
    X(SpotLight, 80)                                                                                                   \
    X(GlobalData, 528)                                                                                                 \
    X(OverlayItem, 112)                                                                                                \
    X(OverlayLine, 48)                                                                                                 \
    X(MeshLod, 16)                                                                                                     \
    X(MeshPart, 192)                                                                                                   \
    X(Instance, 160)                                                                                                   \
    X(Light, 64)                                                                                                       \
    X(LightShape, 16)                                                                                                  \
    X(MaterialRow, 16)                                                                                                 \
    X(RayViewParams, 20)                                                                                               \
    X(SkinParams, 80)

#ifdef __cplusplus
    #define TAU_GPU_SIZE_CHECK(T, n)                                                                                   \
        static_assert(sizeof(T) == n, #T " is not " #n " bytes: C++ padding or a changed record, see gpu_structs.h");
    TAU_GPU_STRUCT_SIZES(TAU_GPU_SIZE_CHECK)
    #undef TAU_GPU_SIZE_CHECK
} // namespace tau::gpu
#endif