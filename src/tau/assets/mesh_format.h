#pragma once

#include "tau/defines.h"
#include "tau/math.h"

// header, submesh records (each followed by its material path and name), part records, then per vertex of all parts
// positions f32x3, normals f32x3, uv0 f32x2, tangents f32x4 (zero: none, shaders derive a frame), u32 part-local
// indices of every part's LODs, stream records (each followed by its name and data)
namespace tau
{
    constexpr u32_t TAU_MESH_MAGIC = 0x48534d54; // "TMSH"
    constexpr u32_t TAU_MESH_VERSION = 4;
    constexpr u32_t MESH_MAX_LODS = 8;

    struct mesh_header_t
    {
        u32_t magic = TAU_MESH_MAGIC;
        u32_t version = TAU_MESH_VERSION;
        u32_t vertex_count = 0;
        u32_t index_count = 0;
        u32_t submesh_count = 0;
        u32_t part_count = 0;
        u32_t stream_count = 0;
        u32_t pad = 0;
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

    // one level of a part's chain; level 0 is what rays see
    struct mesh_lod_t
    {
        u32_t first_index = 0;
        u32_t index_count = 0;
        // simplification error in mesh units, summed over the levels before
        f32 error = 0.0f;
    };

    // a submesh, or a spatial chunk of a large one, with its own vertices
    struct mesh_part_record_t
    {
        u32_t submesh = 0;
        u32_t first_vertex = 0;
        u32_t vertex_count = 0;
        u32_t lod_count = 0;
        mesh_lod_t lods[MESH_MAX_LODS];
        vec3 local_center;
        f32 local_radius = 0.0f;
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
