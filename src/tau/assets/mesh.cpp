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
    static_assert(sizeof(mesh_meshlet_t) == sizeof(gpu::Meshlet), "the cooked meshlet is uploaded as it is");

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
            .meshlet_count = header.meshlet_count,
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
            bool valid =
                in.ok && record.submesh < header.submesh_count && record.lod_count >= 1 &&
                record.lod_count <= MESH_MAX_LODS && record.first_vertex + record.vertex_count <= header.vertex_count &&
                record.first_meshlet_vertex <= header.meshlet_vertex_count &&
                record.first_meshlet_triangle_byte <= header.meshlet_triangle_bytes &&
                record.first_primitive_meshlet + record.lods[0].triangle_count <= header.primitive_meshlet_count;
            for (u32_t l = 0; valid && l < record.lod_count; l++)
            {
                valid = record.first_meshlet + record.lods[l].first_meshlet + record.lods[l].meshlet_count <=
                        header.meshlet_count;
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
            part.first_meshlet = record.first_meshlet;
            part.first_meshlet_vertex = record.first_meshlet_vertex;
            part.first_meshlet_triangle_byte = record.first_meshlet_triangle_byte;
            part.first_primitive_meshlet = record.first_primitive_meshlet;
            part.aabb_min = record.aabb_min;
            part.aabb_max = record.aabb_max;
            part.local_center = record.local_center;
            part.local_radius = record.local_radius;
        }

        // the file's runs, placed in the buffer at aligned offsets (tangents and meshlets are read 16 bytes wide)
        const VkDeviceSize vertices = asset.vertex_count;
        struct run_t
        {
            VkDeviceSize size;
            VkDeviceSize at = 0;
            std::size_t file = 0;
        };
        run_t runs[] = {
            {vertices * 12},
            {vertices * 12},
            {vertices * 8},
            {vertices * 16},
            {VkDeviceSize(header.meshlet_count) * sizeof(mesh_meshlet_t)},
            {VkDeviceSize(header.meshlet_vertex_count) * 4},
            {header.meshlet_triangle_bytes},
            {VkDeviceSize(header.primitive_meshlet_count) * 2},
        };
        VkDeviceSize data_size = 0;
        for (run_t& r : runs)
        {
            data_size = (data_size + 15) & ~VkDeviceSize(15);
            r.at = data_size;
            r.file = in.at;
            data_size += r.size;
            in.at += r.size;
        }
        if (in.at > bytes.size())
        {
            TAU_LOG_ERROR("MESH", "Truncated vertex or meshlet data in: {}", cooked_path);
            return std::nullopt;
        }
        if (vertices == 0) { return asset; }

        // the extra streams: skin and morph deltas go to the GPU after the core data, the rest stays here
        std::span<const u8_t> skin;
        std::vector<std::span<const u8_t>> morph_positions;
        std::vector<std::span<const u8_t>> morph_normals;
        for (u32_t i = 0; i < header.stream_count && in.ok; i++)
        {
            const mesh_stream_record_t record = in.read<mesh_stream_record_t>();
            in.string(record.name_length);
            const std::size_t size = std::size_t(record.count) * record.element_size;
            if (!in.ok || in.at + size > bytes.size()) { break; }
            const std::span<const u8_t> data = bytes.subspan(in.at, size);
            in.at += size;
            const bool per_vertex = record.count == asset.vertex_count;
            switch (record.kind)
            {
            case mesh_stream_e::SKIN:
                if (per_vertex && record.element_size == 16) { skin = data; }
                break;
            case mesh_stream_e::SKIN_BOXES:
                if (record.element_size == 24)
                {
                    asset.joint_boxes.resize(std::size_t(record.count) * 6);
                    std::memcpy(asset.joint_boxes.data(), data.data(), size);
                }
                break;
            case mesh_stream_e::MORPH_POSITION:
                if (per_vertex && record.element_size == 12)
                {
                    morph_positions.push_back(data);
                    morph_normals.emplace_back();
                }
                break;
            case mesh_stream_e::MORPH_NORMAL:
                if (per_vertex && record.element_size == 12 && !morph_normals.empty()) { morph_normals.back() = data; }
                break;
            case mesh_stream_e::MORPH_WEIGHTS:
                if (record.element_size == 4)
                {
                    asset.default_weights.resize(record.count);
                    std::memcpy(asset.default_weights.data(), data.data(), size);
                }
                break;
            default: break;
            }
        }
        if (!in.ok)
        {
            TAU_LOG_ERROR("MESH", "Truncated stream table in: {}", cooked_path);
            return std::nullopt;
        }
        asset.morph_targets = static_cast<u32_t>(morph_positions.size());
        asset.default_weights.resize(asset.morph_targets, 0.0f);

        const VkDeviceSize skin_at = (data_size + 15) & ~VkDeviceSize(15);
        const VkDeviceSize morphs_at = skin_at + skin.size();
        const VkDeviceSize total_size = morphs_at + VkDeviceSize(asset.morph_targets) * vertices * 24;

        const renderer::transfer::staging_t staging = renderer::transfer::stage(total_size);
        if (!staging.data)
        {
            TAU_LOG_ERROR("MESH", "Failed to allocate staging memory for: {}", cooked_path);
            return std::nullopt;
        }
        u8_t* const staged = static_cast<u8_t*>(staging.data);
        for (const run_t& r : runs) { std::memcpy(staged + r.at, bytes.data() + r.file, r.size); }
        if (!skin.empty()) { std::memcpy(staged + skin_at, skin.data(), skin.size()); }
        for (u32_t t = 0; t < asset.morph_targets; t++)
        {
            u8_t* const target = staged + morphs_at + VkDeviceSize(t) * vertices * 24;
            std::memcpy(target, morph_positions[t].data(), vertices * 12);
            if (morph_normals[t].empty()) { std::memset(target + vertices * 12, 0, vertices * 12); }
            else
            {
                std::memcpy(target + vertices * 12, morph_normals[t].data(), vertices * 12);
            }
        }

        const VkBufferCreateInfo buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = total_size,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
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
        renderer::device::name_allocation(asset.allocation, "mesh buffers");

        assets::await_upload(renderer::transfer::upload_buffer(staging, asset.buffer, total_size));

        const VkDeviceAddress base = renderer::get_buffer_address(asset.buffer);
        asset.positions = base + runs[0].at;
        asset.normals = base + runs[1].at;
        asset.uvs = base + runs[2].at;
        asset.tangents = base + runs[3].at;
        asset.meshlets = base + runs[4].at;
        asset.meshlet_vertices = base + runs[5].at;
        asset.meshlet_triangles = base + runs[6].at;
        asset.primitive_meshlets = base + runs[7].at;
        asset.skin = skin.empty() ? 0 : base + skin_at;
        asset.morphs = asset.morph_targets > 0 ? base + morphs_at : 0;
        asset.buffer_size = total_size;

        // level 0's meshlet spheres, kept on the CPU (the transparent pass sorts by them)
        std::vector<vec4>& spheres = asset.meshlet_spheres;
        for (const mesh_part_t& part : asset.parts)
        {
            if (part.lod_count == 0) { continue; }
            for (u32_t m = 0; m < part.lods[0].meshlet_count; m++)
            {
                mesh_meshlet_t meshlet;
                const u32_t index = part.first_meshlet + part.lods[0].first_meshlet + m;
                std::memcpy(&meshlet, bytes.data() + runs[4].file + std::size_t(index) * sizeof(mesh_meshlet_t),
                            sizeof(meshlet));
                spheres.push_back({meshlet.center.x, meshlet.center.y, meshlet.center.z, meshlet.radius});
            }
        }
        renderer::geometry::track_mesh(static_cast<i64>(total_size), 1);
        return asset;
    }

    void asset_loader_t<mesh_t>::publish(mesh_t& mesh)
    {
        // after the copy: the frame that builds the BLASes acquires the buffer
        std::vector<gpu::MeshPart> records(mesh.parts.size());
        for (std::size_t i = 0; i < mesh.parts.size(); i++)
        {
            records[i] = part_record(mesh, mesh.parts[i], {mesh.positions, mesh.normals, mesh.tangents});
        }
        mesh.first_part_slot = renderer::geometry::add_parts(records, false, mesh.meshlet_spheres);
        mesh.meshlet_spheres = {};
    }

    gpu::MeshPart part_record(const mesh_t& mesh, const mesh_part_t& part, const mesh_streams_t& streams)
    {
        const VkDeviceAddress first = part.first_vertex;
        gpu::MeshPart r = {};
        r.positions = streams.positions + first * 12;
        r.normals = streams.normals + first * 12;
        r.uvs = mesh.uvs + first * 8;
        r.tangents = streams.tangents + first * 16;
        r.meshlets = mesh.meshlets + VkDeviceAddress(part.first_meshlet) * sizeof(gpu::Meshlet);
        r.meshlet_vertices = mesh.meshlet_vertices + VkDeviceAddress(part.first_meshlet_vertex) * 4;
        r.meshlet_triangles = mesh.meshlet_triangles + part.first_meshlet_triangle_byte;
        r.primitive_meshlets = mesh.primitive_meshlets + VkDeviceAddress(part.first_primitive_meshlet) * 2;
        r.vertex_count = part.vertex_count;
        r.lod_count = part.lod_count;
        for (u32_t l = 0; l < MESH_MAX_LODS; l++)
        {
            const mesh_lod_t& lod = part.lods[l];
            r.lods[l] = {lod.first_meshlet, lod.meshlet_count, lod.triangle_count, lod.error};
        }
        r.aabb_min = part.aabb_min;
        r.aabb_max = part.aabb_max;
        r.bounds = {part.local_center, part.local_radius};
        return r;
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
