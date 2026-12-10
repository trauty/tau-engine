#include "skinning.h"

#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <mutex>
#include <span>
#include <vector>

namespace tau::renderer::skinning
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/skin.slang";
        constexpr u32_t GROUP_SIZE = 64;

        struct job_t
        {
            gpu::SkinParams params;
            // float4 rows x3 per joint
            std::vector<vec4> palette;
            std::vector<f32> weights;
            u32_t first_slot = 0;
            u32_t part_count = 0;
        };

        struct state_t
        {
            pipelines::pipeline_h pipeline;
            std::mutex mutex;
            // queued by the syncs, then this frame's being recorded with their uploaded parameters
            std::vector<job_t> jobs;
            std::vector<job_t> recording;
            std::vector<VkDeviceAddress> params;
            // this frame's skin pass, invalid without one
            graph::pass_h pass;
            u32_t copies = 0;
            u64_t bytes = 0;
            u32_t deformed = 0;
            u64_t vertices = 0;
        };

        state_t g;

        void record(const graph::record_ctx_t& rc, const void*)
        {
            if (!pipelines::bind(rc, g.pipeline, frame::view_globals_offset(0))) { return; }

            constexpr VkPipelineStageFlags2 BUILD = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            // last frame's readers of the copies (vertex fetch, ray hits, refits) before the overwrite
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);

            for (std::size_t i = 0; i < g.params.size(); i++)
            {
                pipelines::push(rc.cmd, {g.params[i], 0, 0, 0});
                vkCmdDispatch(rc.cmd, (g.recording[i].params.vertex_count + GROUP_SIZE - 1) / GROUP_SIZE, 1, 1);
            }

            // the new poses for the BLAS work (build input) and every later reader
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  BUILD | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        }
    } // namespace

    void init() { g.pipeline = pipelines::find(SHADER_PATH, "skin"); }

    void shutdown()
    {
        g.pipeline = {};
        std::scoped_lock lock(g.mutex);
        g.jobs.clear();
        g.recording.clear();
        g.params.clear();
    }

    bool create(const mesh_t& mesh, u64_t mesh_guid, copy_t& out)
    {
        out = {};
        const VkDeviceSize vertices = mesh.vertex_count;
        if (vertices == 0 || mesh.parts.empty()) { return false; }

        out.tangents_at = (vertices * 36 + 15) & ~VkDeviceSize(15);
        const VkDeviceSize size = out.tangents_at + vertices * 16;
        const VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        };
        const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
        if (vmaCreateBuffer(ctx.allocator, &info, &alloc, &out.buffer, &out.allocation, nullptr) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("SKINNING", "Out of device memory for a {} byte deformed copy", size);
            out = {};
            return false;
        }
        device::name(out.buffer, VK_OBJECT_TYPE_BUFFER, "Deformed copy");
        device::name_allocation(out.allocation, "skinned copies");
        out.address = get_buffer_address(out.buffer);
        out.vertex_count = mesh.vertex_count;
        out.mesh = mesh_guid;
        out.source = mesh.buffer;

        // the mesh's records with the copy's vertex streams
        std::vector<gpu::MeshPart> records(mesh.parts.size());
        for (std::size_t i = 0; i < mesh.parts.size(); i++)
        {
            records[i] = part_record(mesh, mesh.parts[i],
                                     {out.address, out.address + vertices * 24, out.address + out.tangents_at});
        }
        // the source's meshlet spheres (bind pose: the transparent pass's sort keys)
        std::vector<vec4> spheres;
        {
            const geometry::parts_lock_t parts = geometry::lock_parts();
            for (std::size_t i = 0; i < mesh.parts.size(); i++)
            {
                const std::span<const vec4> part = parts.spheres(mesh.first_part_slot + static_cast<u32_t>(i));
                const std::size_t n = mesh.parts[i].lod_count > 0 ? mesh.parts[i].lods[0].meshlet_count : 0;
                const std::size_t kept = std::min(n, part.size());
                spheres.insert(spheres.end(), part.begin(), part.begin() + static_cast<std::ptrdiff_t>(kept));
                spheres.resize(spheres.size() + (n - kept), vec4{0.0f, 0.0f, 0.0f, 0.0f});
            }
        }
        out.first_slot = geometry::add_parts(records, true, spheres);
        out.part_count = static_cast<u32_t>(records.size());

        std::scoped_lock lock(g.mutex);
        g.copies++;
        g.bytes += size;
        return true;
    }

    void destroy(copy_t& copy)
    {
        if (copy.buffer == VK_NULL_HANDLE) { return; }
        geometry::remove_parts(copy.first_slot, copy.part_count);
        deletion::retire(deletion::buffer(copy.buffer, copy.allocation));
        {
            std::scoped_lock lock(g.mutex);
            // queued poses (a failed frame's too) never write it
            std::erase_if(g.jobs, [&](const job_t& j) { return j.params.copy == copy.address; });
            g.copies--;
            g.bytes -= copy.tangents_at + VkDeviceSize(copy.vertex_count) * 16;
        }
        copy = {};
    }

    void deform(copy_t& copy, const mesh_t& mesh, std::span<const mat4> palette, std::span<const f32> weights)
    {
        if (copy.buffer == VK_NULL_HANDLE || mesh.vertex_count != copy.vertex_count) { return; }
        // a palette short of the joints the skin names would be read past its end: the rest pose instead
        const std::size_t joints = mesh.joint_boxes.size() / 6;
        if (!palette.empty() && palette.size() < joints)
        {
            TAU_LOG_WARN("SKINNING", "A pose of {} joints for a skin of {}: drawn unskinned", palette.size(), joints);
            palette = {};
        }

        job_t job;
        job.params = {
            .positions = mesh.positions,
            .normals = mesh.normals,
            .tangents = mesh.tangents,
            .skin = palette.empty() ? 0 : mesh.skin,
            .morphs = mesh.morphs,
            .copy = copy.address,
            .vertex_count = copy.vertex_count,
            .target_count = mesh.morph_targets,
            .flags = copy.written ? 0u : TAU_SKIN_FIRST,
            .tangents_at = static_cast<u32_t>(copy.tangents_at),
        };
        // rows of each joint's 3x4
        job.palette.reserve(palette.size() * 3);
        for (const mat4& m : palette)
        {
            for (u32_t r = 0; r < 3; r++) { job.palette.push_back({m[0][r], m[1][r], m[2][r], m[3][r]}); }
        }
        // the mesh's defaults where the component has none
        job.weights.assign(mesh.default_weights.begin(), mesh.default_weights.end());
        for (std::size_t k = 0; k < weights.size() && k < job.weights.size(); k++) { job.weights[k] = weights[k]; }
        job.first_slot = copy.first_slot;
        job.part_count = copy.part_count;
        copy.weights.assign(weights.begin(), weights.end());
        copy.written = true;

        std::scoped_lock lock(g.mutex);
        g.jobs.push_back(std::move(job));
    }

    void build(graph::graph_t& g_graph)
    {
        ZoneScopedN("Skinning");
        std::scoped_lock lock(g.mutex);
        g.recording.clear();
        std::swap(g.recording, g.jobs);
        g.params.clear();
        g.pass = {};
        g.deformed = static_cast<u32_t>(g.recording.size());
        g.vertices = 0;
        if (g.recording.empty()) { return; }

        for (job_t& job : g.recording)
        {
            if (!job.palette.empty())
            {
                job.params.palette = upload_frame_data(job.palette.data(), job.palette.size() * sizeof(vec4));
            }
            if (!job.weights.empty())
            {
                job.params.weights = upload_frame_data(job.weights.data(), job.weights.size() * sizeof(f32));
            }
            g.params.push_back(upload_frame_data(&job.params, sizeof(job.params)));
            g.vertices += job.params.vertex_count;
            geometry::refit_parts(job.first_slot, job.part_count);
        }
        g.pass = graph::add_pass(g_graph, "Skin", &record, nullptr, 0, graph::PASS_SIDE_EFFECT);
    }

    void commit(const graph::graph_t& world)
    {
        std::scoped_lock lock(g.mutex);
        if (g.pass.valid() && graph::failed(world, g.pass))
        {
            // queued again; a newer pose of the same copy replaces it and keeps its first-frame flag
            for (job_t& old : g.recording)
            {
                const auto newer = std::find_if(g.jobs.begin(), g.jobs.end(),
                                                [&](const job_t& j) { return j.params.copy == old.params.copy; });
                if (newer != g.jobs.end()) { newer->params.flags |= old.params.flags & TAU_SKIN_FIRST; }
                else
                {
                    g.jobs.push_back(std::move(old));
                }
            }
        }
        g.recording.clear();
        g.pass = {};
    }

    stats_t stats()
    {
        std::scoped_lock lock(g.mutex);
        return {g.copies, g.bytes, g.deformed, g.vertices};
    }

    void write_stats(u32_t, stats::sink_t& out)
    {
        const stats_t s = stats();
        if (s.copies == 0 && s.deformed == 0) { return; }
        out.line("skinning: {} deformed last frame ({} vertices), {} copies ({:.1f} MB)", s.deformed, s.vertices,
                 s.copies, static_cast<f64>(s.bytes) / (1024.0 * 1024.0));
    }
} // namespace tau::renderer::skinning
