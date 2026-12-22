#pragma once

#include "tau/asset.h"
#include "tau/assets/mesh_format.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/bvh.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/vulkan.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    // what a mesh that failed to load is drawn with instead
    inline constexpr const char* FALLBACK_MESH_PATH = "engine://assets/models/fallback_mesh.glb/Cube.002.mesh";

    struct material_t;

    struct TAU_ENGINE_API submesh_t
    {
        // its parts are contiguous
        u32 first_part = 0;
        u32 part_count = 0;
        vec3 local_center;
        f32 local_radius = 0.0f;

        asset_t<material_t> material;
        std::string material_name;
    };

    // a submesh or a spatial chunk of one, with its own vertices and meshlets (part-local vertex refs)
    struct TAU_ENGINE_API mesh_part_t
    {
        u32 submesh = 0;
        u32 first_vertex = 0;
        u32 vertex_count = 0;
        u32 lod_count = 0;
        // part-relative meshlet runs
        mesh_lod_t lods[MESH_MAX_LODS];
        // the part's data in the mesh's meshlet arrays
        u32 first_meshlet = 0;
        u32 first_meshlet_vertex = 0;
        u32 first_meshlet_triangle_byte = 0;
        u32 first_primitive_meshlet = 0;
        vec3 aabb_min;
        vec3 aabb_max;
        vec3 local_center;
        f32 local_radius = 0.0f;
    };

    struct TAU_ENGINE_API mesh_t
    {
        static constexpr std::string_view type_key = "mesh";

        u32 vertex_count = 0;
        u32 meshlet_count = 0;

        // all submeshes
        vec3 local_center;
        f32 local_radius = 0.0f;

        std::vector<submesh_t> submeshes;
        std::vector<mesh_part_t> parts;

        // its own buffer, never moved (VMA suballocates): positions f32x3, normals f32x3, uv0 f32x2, tangents f32x4,
        // meshlets, meshlet vertices u32, meshlet triangles u8 x3, primitive meshlets u16, each at the address below
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress positions = 0;
        VkDeviceAddress normals = 0;
        VkDeviceAddress uvs = 0;
        VkDeviceAddress tangents = 0;
        VkDeviceAddress meshlets = 0;
        VkDeviceAddress meshlet_vertices = 0;
        VkDeviceAddress meshlet_triangles = 0;
        VkDeviceAddress primitive_meshlets = 0;
        VkDeviceSize buffer_size = 0;

        // deformation, in the same buffer; 0 / empty without: per vertex joints u16 x4 + weights unorm16 x4
        VkDeviceAddress skin = 0;
        // per morph target: position deltas f32 x3 per vertex, then normal deltas (zero where the file has none)
        VkDeviceAddress morphs = 0;
        u32 morph_targets = 0;
        std::vector<f32> default_weights;
        // per joint: mesh-space min, max of the vertices it moves (mesh_format.h)
        std::vector<f32> joint_boxes;

        bool deformable() const { return skin != 0 || morph_targets > 0; }

        // contiguous, from publish on
        u32 first_part_slot = ~0u;
        // level 0, load to publish (handed to geometry)
        std::vector<vec4> meshlet_spheres;
        std::vector<u32> meshlet_cones;

        // software rays (devices without ray queries): every part's BVH in a buffer of its own (bvh.h), the refs
        // load to publish (handed to geometry); a part without one: rays miss it
        VkBuffer bvh_buffer = VK_NULL_HANDLE;
        VmaAllocation bvh_allocation = VK_NULL_HANDLE;
        std::vector<renderer::bvh::part_ref_t> part_bvhs;
    };

    // the part table record of a part; vertex streams from the given bases (the mesh's or a deformed copy's), meshlets
    // from the mesh
    struct mesh_streams_t
    {
        VkDeviceAddress positions = 0;
        VkDeviceAddress normals = 0;
        VkDeviceAddress tangents = 0;
    };
    TAU_ENGINE_API gpu::MeshPart part_record(const mesh_t& mesh, const mesh_part_t& part,
                                             const mesh_streams_t& streams);

    template <>
    struct TAU_ENGINE_API asset_loader_t<mesh_t>
    {
        static std::optional<mesh_t> load(const std::string& path, std::span<const u8> bytes);
        // parts and BLASes, after the copy
        static void publish(mesh_t& mesh);
        static void unload(mesh_t& mesh);
        static void deps(const mesh_t& mesh, std::vector<asset_handle_t>& out);
    };
} // namespace tau