#include "mesh.h"

#include "tau/asset.h"
#include "tau/assets/bytes.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh_format.h"
#include "tau/log.h"
#include "tau/render/geometry.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"
#include "tau/rhi/vulkan.h"
#include "vulkan/vulkan_core.h"

#include <cstring>
#include <mutex>
#include <optional>
#include <vector>

namespace tau
{
    std::optional<mesh_t> asset_loader_t<mesh_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        std::string cooked_path = tau::assets::cooked_path(tau::get_type_id<mesh_t>(), path);

        byte_reader_t in{bytes};
        const mesh_header_t header = in.read<mesh_header_t>();
        if (!in.ok || header.magic != TAU_MESH_MAGIC)
        {
            TAU_LOG_ERROR("MESH", "Invalid .taumesh file: {}", cooked_path);
            return std::nullopt;
        }
        if (header.version != TAU_MESH_VERSION)
        {
            TAU_LOG_ERROR("MESH", "Unsupported .taumesh version {} (engine expects {}), recook: {}", header.version,
                          TAU_MESH_VERSION, cooked_path);
            return std::nullopt;
        }

        mesh_t asset = {
            .vertex_count = header.vertex_count,
            .index_count = header.index_count,
            .local_center = header.local_center,
            .local_radius = header.local_radius,
        };

        asset.submeshes.reserve(header.submesh_count);
        for (u32_t i = 0; i < header.submesh_count; i++)
        {
            const mesh_submesh_record_t record = in.read<mesh_submesh_record_t>();
            const std::string material_path = in.string(record.material_path_length);
            if (!in.ok || record.first_part + record.part_count > header.part_count)
            {
                TAU_LOG_ERROR("MESH", "Truncated submesh table in: {}", cooked_path);
                return std::nullopt;
            }

            submesh_t& submesh = asset.submeshes.emplace_back();
            submesh.first_part = record.first_part;
            submesh.part_count = record.part_count;
            submesh.local_center = record.local_center;
            submesh.local_radius = record.local_radius;
            submesh.material_name = in.string(record.material_name_length);

            const std::string resolved = assets::resolve(record.material_guid, material_path);
            if (!resolved.empty()) { submesh.material = assets::load_ref<material_t>(resolved); }
        }

        asset.parts.reserve(header.part_count);
        for (u32_t i = 0; i < header.part_count; i++)
        {
            const mesh_part_record_t record = in.read<mesh_part_record_t>();
            bool valid = in.ok && record.submesh < header.submesh_count && record.lod_count >= 1 &&
                         record.lod_count <= MESH_MAX_LODS &&
                         record.first_vertex + record.vertex_count <= header.vertex_count;
            for (u32_t l = 0; valid && l < record.lod_count; l++)
            {
                valid = record.lods[l].first_index + record.lods[l].index_count <= header.index_count;
            }
            if (!valid)
            {
                TAU_LOG_ERROR("MESH", "Invalid part table in: {}", cooked_path);
                return std::nullopt;
            }

            mesh_part_t& part = asset.parts.emplace_back();
            part.submesh = record.submesh;
            part.first_vertex = record.first_vertex;
            part.vertex_count = record.vertex_count;
            part.lod_count = record.lod_count;
            std::memcpy(part.lods, record.lods, sizeof(part.lods));
            part.local_center = record.local_center;
            part.local_radius = record.local_radius;
        }

        // the core streams and the indices sit together in the file, in the buffer's order
        const VkDeviceSize vertices = asset.vertex_count;
        const VkDeviceSize data_size = vertices * (12 + 12 + 8 + 16) + VkDeviceSize(asset.index_count) * 4;
        if (in.at + data_size > bytes.size())
        {
            TAU_LOG_ERROR("MESH", "Truncated vertex or index data in: {}", cooked_path);
            return std::nullopt;
        }
        if (data_size == 0) { return asset; }

        const renderer::transfer::staging_t staging = renderer::transfer::stage(data_size);
        if (!staging.data)
        {
            TAU_LOG_ERROR("MESH", "Failed to allocate staging memory for: {}", cooked_path);
            return std::nullopt;
        }
        std::memcpy(staging.data, bytes.data() + in.at, data_size);

        const VkBufferCreateInfo buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = data_size,
            .usage =
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                (renderer::ctx.caps.ray_query ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                              : VkBufferUsageFlags(0)),
        };
        const VmaAllocationCreateInfo alloc_info = {.usage = VMA_MEMORY_USAGE_AUTO};
        if (vmaCreateBuffer(renderer::ctx.allocator, &buffer_info, &alloc_info, &asset.buffer, &asset.allocation,
                            nullptr) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("MESH", "Failed to allocate GPU memory for: {}", cooked_path);
            renderer::transfer::discard(staging);
            return std::nullopt;
        }
        renderer::device::name(asset.buffer, VK_OBJECT_TYPE_BUFFER, path.c_str());

        VkCommandBuffer cmd_buf = renderer::transfer::begin();
        const VkBufferCopy copy_region = {.srcOffset = staging.offset, .dstOffset = 0, .size = data_size};
        vkCmdCopyBuffer(cmd_buf, staging.buffer, asset.buffer, 1, &copy_region);

        const bool is_same_queue_fam = renderer::ctx.queue_fam_indices.transfer_family.value() ==
                                       renderer::ctx.queue_fam_indices.graphics_family.value();
        VkBufferMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = is_same_queue_fam ? (VkAccessFlags)(VK_ACCESS_SHADER_READ_BIT |
                                                                 VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR)
                                               : (VkAccessFlags)0,
            .srcQueueFamilyIndex = renderer::ctx.queue_fam_indices.transfer_family.value(),
            .dstQueueFamilyIndex = renderer::ctx.queue_fam_indices.graphics_family.value(),
            .buffer = asset.buffer,
            .size = data_size,
        };
        vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             is_same_queue_fam ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                                               : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
        renderer::transfer::submit(cmd_buf, &staging);
        if (!is_same_queue_fam)
        {
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            renderer::transfer::acquire(barrier);
        }

        const VkDeviceAddress base = renderer::get_buffer_address(asset.buffer);
        asset.positions = base;
        asset.normals = base + vertices * 12;
        asset.uvs = base + vertices * 24;
        asset.tangents = base + vertices * 32;
        asset.indices = base + vertices * 48;
        asset.buffer_size = data_size;

        std::vector<gpu::MeshPart> records(asset.parts.size());
        for (std::size_t i = 0; i < asset.parts.size(); i++)
        {
            const mesh_part_t& part = asset.parts[i];
            gpu::MeshPart& r = records[i];
            r.positions = asset.positions + VkDeviceAddress(part.first_vertex) * 12;
            r.normals = asset.normals + VkDeviceAddress(part.first_vertex) * 12;
            r.uvs = asset.uvs + VkDeviceAddress(part.first_vertex) * 8;
            r.tangents = asset.tangents + VkDeviceAddress(part.first_vertex) * 16;
            r.indices = asset.indices;
            r.vertex_count = part.vertex_count;
            r.lod_count = part.lod_count;
            for (u32_t l = 0; l < MESH_MAX_LODS; l++)
            {
                r.lods[l] = {part.lods[l].first_index, part.lods[l].index_count, part.lods[l].error, 0};
            }
            r.bounds = {part.local_center, part.local_radius};
        }
        asset.first_part_slot = renderer::geometry::add_parts(records);
        renderer::geometry::track_mesh(static_cast<i64>(data_size), 1);
        return asset;
    }

    void asset_loader_t<mesh_t>::deps(const mesh_t& mesh, std::vector<asset_handle_t>& out)
    {
        for (const submesh_t& submesh : mesh.submeshes)
        {
            if (submesh.material.is_valid()) { out.push_back(submesh.material); }
        }
    }

    void asset_loader_t<mesh_t>::unload(mesh_t& mesh)
    {
        renderer::geometry::remove_parts(mesh.first_part_slot, static_cast<u32_t>(mesh.parts.size()));
        if (mesh.buffer != VK_NULL_HANDLE)
        {
            renderer::deletion::retire(renderer::deletion::buffer(mesh.buffer, mesh.allocation));
            renderer::geometry::track_mesh(-static_cast<i64>(mesh.buffer_size), -1);
        }
    }
} // namespace tau
