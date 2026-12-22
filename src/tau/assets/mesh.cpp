#include "mesh.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/geometry.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"
#include "tau/rhi/vulkan.h"
#include "vulkan/vulkan_core.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace tau
{
    static_assert(sizeof(mesh_meshlet_t) == sizeof(gpu::Meshlet), "the cooked meshlet is uploaded as it is");

    namespace
    {
        // a mesh this slow to give BVHs is logged
        constexpr f64 BVH_LOG_MS = 50.0;

        // software rays: each part's BVH over its level-0 triangles (meshlet order: their primitive indices), packed
        // into one buffer; a file whose meshlets name triangles or vertices outside their part gets none
        void build_bvhs(const std::string& path, mesh_t& asset, std::span<const u8> positions,
                        std::span<const u8> meshlets, std::span<const u8> meshlet_vertices,
                        std::span<const u8> meshlet_triangles)
        {
            ZoneScopedN("Mesh BVHs");
            const auto start = std::chrono::steady_clock::now();
            std::vector<renderer::bvh::part_t> built(asset.parts.size());
            std::vector<vec3> part_positions;
            std::vector<u32> indices;
            u64 triangles_total = 0;
            for (size_t p = 0; p < asset.parts.size(); p++)
            {
                const mesh_part_t& part = asset.parts[p];
                const u32 triangles = part.lods[0].triangle_count;
                if (triangles == 0) { continue; }
                part_positions.resize(part.vertex_count);
                std::memcpy(part_positions.data(), positions.data() + size_t(part.first_vertex) * 12,
                            size_t(part.vertex_count) * 12);
                indices.assign(size_t(triangles) * 3, ~0u);
                bool valid = true;
                for (u32 m = 0; valid && m < part.lods[0].meshlet_count; m++)
                {
                    mesh_meshlet_t meshlet;
                    const size_t index = size_t(part.first_meshlet) + part.lods[0].first_meshlet + m;
                    std::memcpy(&meshlet, meshlets.data() + index * sizeof(meshlet), sizeof(meshlet));
                    const u32 count = (meshlet.counts >> 8) & 0xFFu;
                    const u32 first = meshlet.triangle_offset / 3;
                    for (u32 t = 0; valid && t < count; t++)
                    {
                        valid = first + t < triangles;
                        for (u32 k = 0; valid && k < 3; k++)
                        {
                            const size_t byte =
                                size_t(part.first_meshlet_triangle_byte) + meshlet.triangle_offset + t * 3 + k;
                            valid = byte < meshlet_triangles.size();
                            if (!valid) { break; }
                            const size_t at =
                                (size_t(part.first_meshlet_vertex) + meshlet.vertex_offset + meshlet_triangles[byte]) *
                                4;
                            valid = at + 4 <= meshlet_vertices.size();
                            if (!valid) { break; }
                            u32 v = 0;
                            std::memcpy(&v, meshlet_vertices.data() + at, 4);
                            valid = v < part.vertex_count;
                            indices[(size_t(first) + t) * 3 + k] = v;
                        }
                    }
                }
                if (!valid || std::find(indices.begin(), indices.end(), ~0u) != indices.end())
                {
                    TAU_LOG_ERROR("MESH", "Part {}'s meshlets do not cover its triangles, no software BVHs: {}", p,
                                  path);
                    return;
                }
                renderer::bvh::build_part(part_positions, indices, built[p]);
                triangles_total += triangles;
            }

            VkDeviceSize total = 0;
            for (const renderer::bvh::part_t& b : built) { total += b.blob.size(); }
            if (total == 0) { return; }
            renderer::transfer::staging_t staging = renderer::transfer::stage(total);
            if (!staging.data)
            {
                TAU_LOG_ERROR("MESH", "Failed to allocate staging memory for the software BVHs of: {}", path);
                return;
            }
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = total,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            if (renderer::device::create_buffer(info, alloc,
                                                {renderer::device::memory_category::RAY_TRACING, "software BVHs"},
                                                asset.bvh_buffer, asset.bvh_allocation) != VK_SUCCESS)
            {
                TAU_LOG_ERROR("MESH", "Failed to allocate GPU memory for the software BVHs of: {}", path);
                return;
            }
            renderer::device::name(asset.bvh_buffer, VK_OBJECT_TYPE_BUFFER, path.c_str());
            u8* const staged = static_cast<u8*>(staging.data);
            const VkDeviceAddress base = renderer::get_buffer_address(asset.bvh_buffer);
            asset.part_bvhs.resize(built.size());
            VkDeviceSize at = 0;
            for (size_t p = 0; p < built.size(); p++)
            {
                renderer::bvh::part_t& b = built[p];
                if (b.blob.empty()) { continue; }
                std::memcpy(staged + at, b.blob.data(), b.blob.size());
                asset.part_bvhs[p] = {
                    .buffer = asset.bvh_buffer,
                    .offset = at,
                    .address = base + at,
                    .bytes = static_cast<u32>(b.blob.size()),
                    .nodes = b.nodes,
                    .triangles = b.triangles,
                    .depths = std::move(b.depths),
                };
                at += b.blob.size();
            }
            assets::await_upload(renderer::transfer::upload_buffer(std::move(staging), asset.bvh_buffer, total));

            const f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (ms >= BVH_LOG_MS)
            {
                TAU_LOG_INFO("MESH", "Software BVHs of {} triangles in {:.0f} ms ({:.1f} MB): {}", triangles_total, ms,
                             static_cast<f64>(total) / (1024.0 * 1024.0), path);
            }
        }
    } // namespace

    std::optional<mesh_t> asset_loader_t<mesh_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const mesh_header_t header = in.read<mesh_header_t>();
        if (!in.ok || header.magic != TAU_MESH_MAGIC)
        {
            TAU_LOG_ERROR("MESH", "Invalid .taumesh file: {}", path);
            return std::nullopt;
        }
        if (header.version != TAU_MESH_VERSION)
        {
            TAU_LOG_ERROR("MESH", "Unsupported .taumesh version {} (engine expects {}), recook: {}", header.version,
                          TAU_MESH_VERSION, path);
            return std::nullopt;
        }

        mesh_t asset = {
            .vertex_count = header.vertex_count,
            .meshlet_count = header.meshlet_count,
            .local_center = header.local_center,
            .local_radius = header.local_radius,
        };

        if (!in.fits(header.submesh_count, sizeof(mesh_submesh_record_t)) ||
            !in.fits(header.part_count, sizeof(mesh_part_record_t)))
        {
            TAU_LOG_ERROR("MESH", "Invalid submesh or part count in: {}", path);
            return std::nullopt;
        }
        asset.submeshes.reserve(header.submesh_count);
        for (u32 i = 0; i < header.submesh_count; i++)
        {
            const mesh_submesh_record_t record = in.read<mesh_submesh_record_t>();
            const std::string material_path = in.string(record.material_path_length);
            if (!in.ok || u64(record.first_part) + record.part_count > header.part_count)
            {
                TAU_LOG_ERROR("MESH", "Truncated submesh table in: {}", path);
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
        for (u32 i = 0; i < header.part_count; i++)
        {
            const mesh_part_record_t record = in.read<mesh_part_record_t>();
            bool valid =
                in.ok && record.submesh < header.submesh_count && record.lod_count >= 1 &&
                record.lod_count <= MESH_MAX_LODS &&
                u64(record.first_vertex) + record.vertex_count <= header.vertex_count &&
                record.first_meshlet_vertex <= header.meshlet_vertex_count &&
                record.first_meshlet_triangle_byte <= header.meshlet_triangle_bytes &&
                u64(record.first_primitive_meshlet) + record.lods[0].triangle_count <= header.primitive_meshlet_count;
            for (u32 l = 0; valid && l < record.lod_count; l++)
            {
                valid = u64(record.first_meshlet) + record.lods[l].first_meshlet + record.lods[l].meshlet_count <=
                        header.meshlet_count;
            }
            if (!valid)
            {
                TAU_LOG_ERROR("MESH", "Invalid part table in: {}", path);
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
            size_t file = 0;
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
            in.skip(r.size);
        }
        if (!in.ok)
        {
            TAU_LOG_ERROR("MESH", "Truncated vertex or meshlet data in: {}", path);
            return std::nullopt;
        }
        if (vertices == 0) { return asset; }

        // the extra streams: skin and morph deltas go to the GPU after the core data, the rest stays here
        std::span<const u8> skin;
        std::vector<std::span<const u8>> morph_positions;
        std::vector<std::span<const u8>> morph_normals;
        for (u32 i = 0; i < header.stream_count && in.ok; i++)
        {
            const mesh_stream_record_t record = in.read<mesh_stream_record_t>();
            in.string(record.name_length);
            const size_t size = size_t(record.count) * record.element_size;
            const std::span<const u8> data = in.view(size);
            if (!in.ok) { break; }
            const bool per_vertex = record.count == asset.vertex_count;
            switch (record.kind)
            {
            case mesh_stream_e::SKIN:
                if (per_vertex && record.element_size == 16) { skin = data; }
                break;
            case mesh_stream_e::SKIN_BOXES:
                if (record.element_size == 24)
                {
                    asset.joint_boxes.resize(size_t(record.count) * 6);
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
            TAU_LOG_ERROR("MESH", "Truncated stream table in: {}", path);
            return std::nullopt;
        }
        asset.morph_targets = static_cast<u32>(morph_positions.size());
        asset.default_weights.resize(asset.morph_targets, 0.0f);

        const VkDeviceSize skin_at = (data_size + 15) & ~VkDeviceSize(15);
        const VkDeviceSize morphs_at = skin_at + skin.size();
        const VkDeviceSize total_size = morphs_at + VkDeviceSize(asset.morph_targets) * vertices * 24;

        renderer::transfer::staging_t staging = renderer::transfer::stage(total_size);
        if (!staging.data)
        {
            TAU_LOG_ERROR("MESH", "Failed to allocate staging memory for: {}", path);
            return std::nullopt;
        }
        u8* const staged = static_cast<u8*>(staging.data);
        for (const run_t& r : runs) { std::memcpy(staged + r.at, bytes.data() + r.file, r.size); }
        if (!skin.empty()) { std::memcpy(staged + skin_at, skin.data(), skin.size()); }
        for (u32 t = 0; t < asset.morph_targets; t++)
        {
            u8* const target = staged + morphs_at + VkDeviceSize(t) * vertices * 24;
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
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | renderer::device::as_input_usage(),
        };
        const VmaAllocationCreateInfo alloc_info = {.usage = VMA_MEMORY_USAGE_AUTO};
        if (renderer::device::create_buffer(buffer_info, alloc_info,
                                            {renderer::device::memory_category::MESHES, "mesh buffers"}, asset.buffer,
                                            asset.allocation) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("MESH", "Failed to allocate GPU memory for: {}", path);
            return std::nullopt;
        }
        renderer::device::name(asset.buffer, VK_OBJECT_TYPE_BUFFER, path.c_str());

        assets::await_upload(renderer::transfer::upload_buffer(std::move(staging), asset.buffer, total_size));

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

        // level 0's meshlet spheres and cones, kept on the CPU (the transparent pass sorts by them)
        std::vector<vec4>& spheres = asset.meshlet_spheres;
        for (const mesh_part_t& part : asset.parts)
        {
            if (part.lod_count == 0) { continue; }
            for (u32 m = 0; m < part.lods[0].meshlet_count; m++)
            {
                mesh_meshlet_t meshlet;
                const u32 index = part.first_meshlet + part.lods[0].first_meshlet + m;
                std::memcpy(&meshlet, bytes.data() + runs[4].file + size_t(index) * sizeof(mesh_meshlet_t),
                            sizeof(meshlet));
                spheres.push_back({meshlet.center.x, meshlet.center.y, meshlet.center.z, meshlet.radius});
                asset.meshlet_cones.push_back(meshlet.cone);
            }
        }
        if (!renderer::ctx.caps.ray_query)
        {
            build_bvhs(path, asset, bytes.subspan(runs[0].file, runs[0].size),
                       bytes.subspan(runs[4].file, runs[4].size), bytes.subspan(runs[5].file, runs[5].size),
                       bytes.subspan(runs[6].file, runs[6].size));
        }
        renderer::geometry::track_mesh(static_cast<i64>(total_size), 1);
        return asset;
    }

    void asset_loader_t<mesh_t>::publish(mesh_t& mesh)
    {
        // after the copy: the BLAS frame acquires the buffer
        std::vector<gpu::MeshPart> records(mesh.parts.size());
        for (size_t i = 0; i < mesh.parts.size(); i++)
        {
            records[i] = part_record(mesh, mesh.parts[i], {mesh.positions, mesh.normals, mesh.tangents});
        }
        mesh.first_part_slot = renderer::geometry::add_parts(
            {.parts = records, .spheres = mesh.meshlet_spheres, .cones = mesh.meshlet_cones, .bvhs = mesh.part_bvhs});
        mesh.meshlet_spheres = {};
        mesh.meshlet_cones = {};
        mesh.part_bvhs = {};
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
        for (u32 l = 0; l < MESH_MAX_LODS; l++)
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
        renderer::geometry::remove_parts(mesh.first_part_slot, static_cast<u32>(mesh.parts.size()));
        if (mesh.buffer != VK_NULL_HANDLE)
        {
            renderer::deletion::retire(renderer::deletion::buffer(mesh.buffer, mesh.allocation));
            renderer::geometry::track_mesh(-static_cast<i64>(mesh.buffer_size), -1);
        }
        if (mesh.bvh_buffer != VK_NULL_HANDLE)
        {
            renderer::deletion::retire(renderer::deletion::buffer(mesh.bvh_buffer, mesh.bvh_allocation));
        }
    }
} // namespace tau
