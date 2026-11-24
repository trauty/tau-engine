#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/shader_shared.h"

// header, submesh records (each followed by its material path and name), part records, then per vertex of all parts
// positions f32x3, normals f32x3, uv0 f32x2, tangents f32x4 (zero: none, shaders derive a frame), meshlet records,
// meshlet vertices (u32, part-local), meshlet triangles (u8 x3, a part's run 4-aligned), primitive meshlets (u16 per
// level-0 triangle in meshlet order: its meshlet, a part's run 4-aligned), stream records (each followed by its name
// and data)
namespace tau
{
    constexpr u32_t TAU_MESH_MAGIC = 0x48534d54; // "TMSH"
    constexpr u32_t TAU_MESH_VERSION = 6;
    constexpr u32_t MESH_MAX_LODS = 8;
    constexpr u32_t MESHLET_MAX_VERTICES = TAU_MESHLET_MAX_VERTICES;
    constexpr u32_t MESHLET_MAX_TRIANGLES = TAU_MESHLET_MAX_TRIANGLES;
    // a visibility id names a triangle meshlet << 7 | triangle; a BLAS numbers level 0's in meshlet order
    constexpr u32_t MESHLET_TRIANGLE_BITS = TAU_MESHLET_TRIANGLE_BITS;

    struct mesh_header_t
    {
        u32_t magic = TAU_MESH_MAGIC;
        u32_t version = TAU_MESH_VERSION;
        u32_t vertex_count = 0;
        u32_t meshlet_count = 0;
        u32_t meshlet_vertex_count = 0;
        u32_t meshlet_triangle_bytes = 0;
        u32_t primitive_meshlet_count = 0;
        u32_t submesh_count = 0;
        u32_t part_count = 0;
        u32_t stream_count = 0;
        vec3 local_center;
        f32 local_radius = 0.0f;
    };

    struct mesh_submesh_record_t
    {
        u32_t first_part = 0;
        u32_t part_count = 0;
        vec3 local_center;
        f32 local_radius = 0.0f;

        u64_t material_guid = 0;
        u32_t material_path_length = 0;
        u32_t material_name_length = 0;
    };

    // one level of a part's chain: a run of its meshlets; level 0 is what rays see
    struct mesh_lod_t
    {
        u32_t first_meshlet = 0;
        u32_t meshlet_count = 0;
        u32_t triangle_count = 0;
        // simplification error in mesh units, summed over the levels before
        f32 error = 0.0f;
    };

    // up to 64 vertices and 124 triangles of one level, as the GPU reads it
    struct mesh_meshlet_t
    {
        // bounding sphere, part space
        vec3 center;
        f32 radius = 0.0f;
        // normal cone: s8 axis xyz, s8 cutoff (meshopt_Bounds)
        u32_t cone = 0;
        // into the part's meshlet vertices / bytes into its meshlet triangles (3 per triangle: / 3 is the first
        // triangle; level 0 comes first, so a level-0 BLAS primitive is that + the triangle)
        u32_t vertex_offset = 0;
        u32_t triangle_offset = 0;
        // vertex count | triangle count << 8
        u32_t counts = 0;
    };

    // a submesh, or a spatial chunk of a large one, with its own vertices and meshlets
    struct mesh_part_record_t
    {
        u32_t submesh = 0;
        u32_t first_vertex = 0;
        u32_t vertex_count = 0;
        u32_t lod_count = 0;
        // part-relative meshlet runs
        mesh_lod_t lods[MESH_MAX_LODS];
        // where the part's meshlet data starts in the mesh's arrays
        u32_t first_meshlet = 0;
        u32_t first_meshlet_vertex = 0;
        u32_t first_meshlet_triangle_byte = 0;
        u32_t first_primitive_meshlet = 0;
        vec3 aabb_min;
        f32 local_radius = 0.0f;
        vec3 aabb_max;
        f32 pad1 = 0.0f;
        vec3 local_center;
        f32 pad2 = 0.0f;
    };

    // per vertex unless noted
    enum class mesh_stream_e : u32_t
    {
        UV1 = 1,        // f32 x2
        COLOR,          // f32 x4
        SKIN,           // joints u16 x4, weights unorm16 x4 summing to 65535; skinned submeshes are never chunked
        SKIN_BOXES,     // per joint: mesh-space min f32 x3, max f32 x3 of the vertices it moves (morph extremes in)
        MORPH_POSITION, // f32 x3 delta, one stream per target, named after it
        MORPH_NORMAL,   // f32 x3 delta
        MORPH_WEIGHTS,  // f32 per target, the mesh's default weights
    };

    struct mesh_stream_record_t
    {
        mesh_stream_e kind = mesh_stream_e::UV1;
        u32_t element_size = 0;
        u32_t count = 0;
        u32_t name_length = 0;
    };
} // namespace tau
