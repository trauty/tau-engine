#pragma once

#include "tau/asset.h"
#include "tau/assets/mesh_format.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/vulkan.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct material_t;

    struct TAU_ENGINE_API submesh_t
    {
        // its parts are contiguous
        u32_t first_part = 0;
        u32_t part_count = 0;
        vec3 local_center;
        f32 local_radius = 0.0f;

        asset_t<material_t> material;
        std::string material_name;
    };

    // a submesh or a spatial chunk of one, with its own vertices; indices are part-local
    struct TAU_ENGINE_API mesh_part_t
    {
        u32_t submesh = 0;
        u32_t first_vertex = 0;
        u32_t vertex_count = 0;
        u32_t lod_count = 0;
        mesh_lod_t lods[MESH_MAX_LODS];
        vec3 local_center;
        f32 local_radius = 0.0f;
    };

    struct TAU_ENGINE_API mesh_t
    {
        static constexpr std::string_view type_key = "mesh";

        u32_t vertex_count = 0;
        u32_t index_count = 0;

        // all submeshes
        vec3 local_center;
        f32 local_radius = 0.0f;

        std::vector<submesh_t> submeshes;
        std::vector<mesh_part_t> parts;

        // its own buffer, never moved (VMA suballocates): positions f32x3, normals f32x3, uv0 f32x2, tangents f32x4,
        // u32 indices, each stream at the address below
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress positions = 0;
        VkDeviceAddress normals = 0;
        VkDeviceAddress uvs = 0;
        VkDeviceAddress tangents = 0;
        VkDeviceAddress indices = 0;
        VkDeviceSize buffer_size = 0;

        // deformation, in the same buffer; 0 / empty without: per vertex joints u16 x4 + weights unorm16 x4
        VkDeviceAddress skin = 0;
        // per morph target: position deltas f32 x3 per vertex, then normal deltas (zero where the file has none)
        VkDeviceAddress morphs = 0;
        u32_t morph_targets = 0;
        std::vector<f32> default_weights;
        // per joint: mesh-space min, max of the vertices it moves (mesh_format.h)
        std::vector<f32> joint_boxes;

        bool deformable() const { return skin != 0 || morph_targets > 0; }

        // its parts' slots in the mesh part table, contiguous
        u32_t first_part_slot = ~0u;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<mesh_t>
    {
        static std::optional<mesh_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void unload(mesh_t& mesh);
        static void deps(const mesh_t& mesh, std::vector<asset_handle_t>& out);
    };
} // namespace tau