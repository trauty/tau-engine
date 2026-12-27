#include "fog_sim.h"

#include "tau/render/settings.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

namespace tau::renderer::fog_sim
{
    namespace
    {
        constexpr const char* PATH = "engine://assets/shaders/fog_sim.slang";
        constexpr u32 MAX_CELLS = 128;
        // a frame catches up by this much, by two steps at least; what is left is dropped
        constexpr f32 MAX_SECONDS = 1.0f / 15.0f;
        constexpr u32 MIN_CATCH_UP = 2;
        // prewarming: steps a frame, fewer where they come to more cells than this
        constexpr u32 WARM_STEPS = 32;
        constexpr u32 MIN_WARM_STEPS = 4;
        constexpr u32 WARM_CELLS = 1u << 20;
        // seconds until every wall has been asked for again
        constexpr f32 WALL_SECONDS = 0.25f;

        enum image_e : u8
        {
            DENSITY,
            VELOCITY,
            PRESSURE,
            WALLS,
            IMAGES,
        };
        constexpr const char* IMAGE_NAMES[IMAGES] = {"FogSimDensity", "FogSimVelocity", "FogSimPressure",
                                                     "FogSimWalls"};
        // half floats lose what small flows add to a full cell
        constexpr VkFormat FORMATS[IMAGES] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                                              VK_FORMAT_R8G8B8A8_UNORM};
        constexpr u32 TEXEL_BYTES[IMAGES] = {4, 8, 4, 4};
        // per face: one more than the cells along each axis
        constexpr u32 FACES[IMAGES] = {0, 1, 0, 1};

        enum kernel_e : u8
        {
            CLEAR,
            TRACE_WALLS,
            ADVECT,
            DIVERGENCE,
            SOLVE,
            PROJECT,
            MOVE,
            KERNELS,
        };
        constexpr const char* ENTRIES[KERNELS] = {"cs_sim_clear",      "cs_sim_walls",    "cs_sim_advect",
                                                  "cs_sim_divergence", "cs_sim_pressure", "cs_sim_project",
                                                  "cs_sim_move"};
        pipelines::pipeline_h g_kernels[KERNELS];

        struct slot_t
        {
            u32 dims[3] = {};
            // render_scene_t::fog_run, fog_time as far as it went
            u64 run = ~0ull;
            f64 seen = 0.0;
            f64 time = 0.0;
            u64 steps = 0;
            // seconds left to prewarm
            f64 warm = 0.0;
            // its images hold nothing yet; the box moved: every wall is asked for
            bool fresh = true;
            bool moved = true;
            mat4 box;
            // the next wall layer
            u32 layer = 0;
        };
        std::vector<slot_t> g_slots;

        struct job_t
        {
            u32 slot = 0;
            u32 steps = 0;
            bool clear = false;
            u32 wall_first = 0;
            u32 wall_count = 0;
            // the first step's parity: down last or first in turn
            u32 parity = 0;
            gpu::FogSimParams p = {};
            graph::image_h images[IMAGES];
            // the speeds before the pressure, what they do not add up to, the density between the axes
            graph::image_h speeds;
            graph::image_h divergence;
            graph::image_h between[2];
        };
        std::vector<job_t> g_jobs;
        // their slots before them
        std::vector<slot_t> g_before;
        graph::pass_h g_pass;
        u32 g_iterations = 4;
        stats_t g_stats;
        std::vector<gpu::FogSource> g_sources;
        std::vector<gpu::ForceField> g_fields;

        struct pass_t
        {
            u32 view_hash = 0;
            u32 iterations = 4;
        };

        graph::image_desc_t image_desc(const u32* dims, VkFormat format, u32 more)
        {
            return {.format = format,
                    .width = dims[0] + more,
                    .height = dims[1] + more,
                    .depth = dims[2] + more,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        }

        void groups(VkCommandBuffer cmd, u32 x, u32 y, u32 z)
        { vkCmdDispatch(cmd, (x + 3) / 4, (y + 3) / 4, (z + 3) / 4); }

        void push(VkCommandBuffer cmd, const gpu::FogSimParams& p)
        { pipelines::push(cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0}); }

        void barrier(VkCommandBuffer cmd)
        {
            graph::memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        // the last step's speeds, read through a sampler and written again after
        void velocity_layout(VkCommandBuffer cmd, VkImage image, bool sampled)
        {
            const VkImageMemoryBarrier2 b = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = sampled ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = sampled ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = sampled ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = sampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkDependencyInfo info = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
            vkCmdPipelineBarrier2(cmd, &info);
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const std::span<const job_t> jobs = graph::pass_list<pass_t, job_t>(data);
            const u32 globals = frame::view_globals_offset(d.view_hash);
            // one that is missing fails the pass before anything is half done
            for (const pipelines::pipeline_h k : g_kernels)
            {
                if (!pipelines::bind(rc, k, globals)) { return; }
            }
            const auto params = [&g](const job_t& j)
            {
                gpu::FogSimParams p = j.p;
                p.pressure = graph::storage_id(g, j.images[PRESSURE]);
                p.walls = graph::storage_id(g, j.images[WALLS]);
                p.density_in = graph::storage_id(g, j.images[DENSITY]);
                p.divergence = j.divergence.valid() ? graph::storage_id(g, j.divergence) : 0u;
                return p;
            };

            u32 steps = 0;
            bool clears = false;
            bool traces = false;
            for (const job_t& j : jobs)
            {
                steps = std::max(steps, j.steps);
                clears = clears || j.clear;
                traces = traces || j.wall_count > 0;
            }
            if (clears)
            {
                pipelines::bind(rc, g_kernels[CLEAR], globals);
                for (const job_t& j : jobs)
                {
                    if (!j.clear) { continue; }
                    gpu::FogSimParams p = params(j);
                    p.density_out = p.density_in;
                    p.velocity_out = graph::storage_id(g, j.images[VELOCITY]);
                    push(rc.cmd, p);
                    groups(rc.cmd, p.dims.x + 1, p.dims.y + 1, p.dims.z + 1);
                }
            }
            if (traces)
            {
                pipelines::bind(rc, g_kernels[TRACE_WALLS], globals);
                for (const job_t& j : jobs)
                {
                    // the share may wrap around to the first layer
                    const u32 layers = j.p.dims.z + 1;
                    for (u32 first = j.wall_first, left = j.wall_count; left > 0; first = 0)
                    {
                        gpu::FogSimParams p = params(j);
                        p.first = first;
                        p.count = std::min(left, layers - first);
                        left -= p.count;
                        push(rc.cmd, p);
                        groups(rc.cmd, p.dims.x + 1, p.dims.y + 1, p.count);
                    }
                }
            }
            if (clears || traces) { barrier(rc.cmd); }

            const auto each = [&](kernel_e kernel, u32 step, auto&& dispatch)
            {
                pipelines::bind(rc, g_kernels[kernel], globals);
                for (const job_t& j : jobs)
                {
                    if (step < j.steps) { dispatch(j); }
                }
            };
            const auto velocities = [&](u32 step, bool sampled)
            {
                for (const job_t& j : jobs)
                {
                    if (step < j.steps) { velocity_layout(rc.cmd, graph::image(g, j.images[VELOCITY]), sampled); }
                }
            };
            for (u32 step = 0; step < steps; step++)
            {
                if (step > 0) { barrier(rc.cmd); }
                velocities(step, true);
                each(ADVECT, step,
                     [&](const job_t& j)
                     {
                         gpu::FogSimParams p = params(j);
                         p.velocity_in = graph::sampled_id(g, j.images[VELOCITY]);
                         p.velocity_out = graph::storage_id(g, j.speeds);
                         push(rc.cmd, p);
                         groups(rc.cmd, p.dims.x + 1, p.dims.y + 1, p.dims.z + 1);
                     });
                velocities(step, false);
                barrier(rc.cmd);
                each(DIVERGENCE, step,
                     [&](const job_t& j)
                     {
                         gpu::FogSimParams p = params(j);
                         p.velocity = graph::storage_id(g, j.speeds);
                         push(rc.cmd, p);
                         groups(rc.cmd, p.dims.x, p.dims.y, p.dims.z);
                     });
                for (u32 i = 0; i < 2 * d.iterations; i++)
                {
                    barrier(rc.cmd);
                    each(SOLVE, step,
                         [&](const job_t& j)
                         {
                             gpu::FogSimParams p = params(j);
                             p.first = i & 1u;
                             push(rc.cmd, p);
                             groups(rc.cmd, (p.dims.x + 1) / 2, p.dims.y, p.dims.z);
                         });
                }
                barrier(rc.cmd);
                each(PROJECT, step,
                     [&](const job_t& j)
                     {
                         gpu::FogSimParams p = params(j);
                         p.velocity = graph::storage_id(g, j.speeds);
                         p.velocity_out = graph::storage_id(g, j.images[VELOCITY]);
                         push(rc.cmd, p);
                         groups(rc.cmd, p.dims.x + 1, p.dims.y + 1, p.dims.z + 1);
                     });
                for (u32 i = 0; i < 3; i++)
                {
                    barrier(rc.cmd);
                    each(MOVE, step,
                         [&](const job_t& j)
                         {
                             const graph::image_h way[4] = {j.images[DENSITY], j.between[0], j.between[1],
                                                            j.images[DENSITY]};
                             const u32 down = ((j.parity + step) & 1u) == 0 ? 2u : 0u;
                             gpu::FogSimParams p = params(j);
                             p.velocity = graph::storage_id(g, j.images[VELOCITY]);
                             p.axis = i == down ? 1u : (i == 1 ? 2u : 0u);
                             p.last = i == 2 ? 1u : 0u;
                             p.density_in = graph::storage_id(g, way[i]);
                             p.density_out = graph::storage_id(g, way[i + 1]);
                             push(rc.cmd, p);
                             groups(rc.cmd, p.dims.x, p.dims.y, p.dims.z);
                         });
                }
            }
        }

        // the shape (rows: world to [-1, 1]^3) may touch the box around c
        bool reaches(const gpu::float4* rows, vec3 c, vec3 half)
        {
            for (i32 k = 0; k < 3; k++)
            {
                const gpu::float4& r = rows[k];
                const f32 at = r.x * c.x + r.y * c.y + r.z * c.z + r.w;
                if (std::abs(at) > 1.0f + std::abs(r.x) * half.x + std::abs(r.y) * half.y + std::abs(r.z) * half.z)
                {
                    return false;
                }
            }
            return true;
        }

        // at least two cells across along each axis, so it holds the middle of one; it gives as much as before
        gpu::FogSource widened(gpu::FogSource s, f32 cell)
        {
            for (gpu::float4& r : s.world_to_local)
            {
                // half its size along the axis is 1 / length
                const f32 share = 1.0f / (cell * length(vec3(r.x, r.y, r.z)));
                if (share >= 1.0f) { continue; }
                r = {r.x * share, r.y * share, r.z * share, r.w * share};
                s.rate *= share;
            }
            return s;
        }

        f32 distance_to(vec3 p, vec3 lo, vec3 hi)
        {
            f32 d2 = 0.0f;
            for (i32 k = 0; k < 3; k++)
            {
                const f32 d = p[k] - std::clamp(p[k], lo[k], hi[k]);
                d2 += d * d;
            }
            return std::sqrt(d2);
        }
    } // namespace

    void init()
    {
        for (u32 k = 0; k < KERNELS; k++) { g_kernels[k] = pipelines::find(PATH, ENTRIES[k]); }
    }

    void shutdown()
    {
        for (pipelines::pipeline_h& k : g_kernels) { k = {}; }
        g_slots.clear();
        g_jobs.clear();
        g_before.clear();
        g_pass = {};
    }

    void restart()
    {
        for (slot_t& s : g_slots) { s.run = ~0ull; }
    }

    void begin_frame()
    {
        g_jobs.clear();
        g_before.clear();
        g_pass = {};
        g_stats = {};
    }

    void release(graph::graph_t& g, u32 slot)
    {
        for (const char* name : IMAGE_NAMES)
        {
            if (graph::persistent_alive(g, name, slot)) { graph::release_persistent(g, name, slot); }
        }
        if (slot < g_slots.size()) { g_slots[slot] = {}; }
    }

    graph::image_h density(graph::graph_t& g, u32 slot)
    {
        return graph::persistent_image(g, IMAGE_NAMES[DENSITY], image_desc(g_slots[slot].dims, FORMATS[DENSITY], 0),
                                       slot);
    }

    state_t add(graph::graph_t& g, const render_scene_t& scene, const render_scene_t::dense_volume_t& v, u32 slot,
                const volumetric_settings_t& set, std::span<const gpu::ForceField> fields, vec3 eye, bool animate)
    {
        if (slot >= g_slots.size()) { g_slots.resize(slot + 1); }
        slot_t& s = g_slots[slot];
        const slot_t before = s;
        const render_scene_t::fog_simulation_t& f = v.simulation;

        u32 dims[3];
        f32 cell[3];
        u64 cells = 1;
        const f32 size = std::max(f.cell * std::max(set.sim_cell_scale, 0.1f), 0.02f);
        for (i32 k = 0; k < 3; k++)
        {
            const f32 len = 2.0f * length(v.box_to_world[k].xyz());
            dims[k] = static_cast<u32>(std::clamp(std::round(len / size), 2.0f, static_cast<f32>(MAX_CELLS)));
            cell[k] = len / static_cast<f32>(dims[k]);
            cells *= dims[k];
        }
        bool alive = true;
        for (const char* name : IMAGE_NAMES) { alive = alive && graph::persistent_alive(g, name, slot); }
        if (!alive || s.run != scene.fog_run || !std::equal(dims, dims + 3, s.dims))
        {
            s = {.run = scene.fog_run, .seen = scene.fog_time, .warm = std::max(static_cast<f64>(f.prewarm), 0.0)};
            std::copy_n(dims, 3, s.dims);
        }
        if (std::memcmp(&s.box, &v.box_to_world, sizeof(mat4)) != 0)
        {
            s.box = v.box_to_world;
            s.moved = true;
        }

        g_stats.volumes++;
        g_stats.cells += cells;
        for (u32 k = 0; k < IMAGES; k++)
        {
            g_stats.bytes += u64(TEXEL_BYTES[k]) * (dims[0] + FACES[k]) * (dims[1] + FACES[k]) * (dims[2] + FACES[k]);
            graph::keep_persistent(g, IMAGE_NAMES[k], slot);
        }

        const f32 dt = 1.0f / std::clamp(set.sim_rate, 1.0f, 240.0f);
        const bool near = distance_to(eye, v.gpu.aabb_lo, v.gpu.aabb_hi) <= set.sim_distance;
        u32 steps = 0;
        if (scene.load_streaming || (s.warm <= 0.0 && (!near || !animate)))
        {
            // nothing to catch up on: the walls are still loading, or it stands still
            s.seen = scene.fog_time;
        }
        else if (s.warm > 0.0)
        {
            const u32 most = std::clamp(static_cast<u32>(WARM_CELLS / cells), MIN_WARM_STEPS, WARM_STEPS);
            steps = static_cast<u32>(std::min(std::ceil(s.warm / dt), static_cast<f64>(most)));
            s.warm = std::max(s.warm - static_cast<f64>(steps) * dt, 0.0);
            s.seen = scene.fog_time;
        }
        else
        {
            // a hair early rather than a frame late
            const f64 owed = std::floor((scene.fog_time - s.seen) / dt + 1e-3);
            const f64 most = std::max(MIN_CATCH_UP, static_cast<u32>(std::ceil(MAX_SECONDS / dt - 1e-3f)));
            steps = static_cast<u32>(std::clamp(owed, 0.0, most));
            s.seen = owed > most ? scene.fog_time : s.seen + owed * dt;
        }
        if (steps == 0 && !s.fresh) { return {false, s.time}; }

        job_t& j = g_jobs.emplace_back();
        g_before.push_back(before);
        g_iterations = std::clamp(set.sim_iterations, 1u, 64u);
        j.slot = slot;
        j.steps = steps;
        j.clear = s.fresh;
        j.parity = static_cast<u32>(s.steps & 1u);
        const u32 layers = dims[2] + 1;
        if (steps > 0)
        {
            const f32 share = static_cast<f32>(layers) * static_cast<f32>(steps) * dt / WALL_SECONDS;
            j.wall_first = s.moved ? 0 : s.layer;
            j.wall_count = s.moved ? layers : std::min(static_cast<u32>(std::ceil(share)), layers);
            s.layer = (j.wall_first + j.wall_count) % layers;
            s.moved = false;
        }
        s.fresh = false;
        s.steps += steps;
        s.time += static_cast<f64>(steps) * dt;
        g_stats.steps += steps;

        gpu::FogSimParams& p = j.p;
        for (i32 k = 0; k < 3; k++)
        {
            const vec3 axis = v.box_to_world[k].xyz();
            p.axes[k] = vec4(axis * (1.0f / length(axis)), 0.0f);
            p.local_to_world[k] = {v.box_to_world[0][k], v.box_to_world[1][k], v.box_to_world[2][k],
                                   v.box_to_world[3][k]};
        }
        p.cell = {cell[0], cell[1], cell[2]};
        p.dt = dt;
        p.dims = {dims[0], dims[1], dims[2]};
        p.weight = f.weight;
        p.drag = std::max(f.drag, 0.0f);
        p.damp = std::exp(-std::max(f.friction, 0.0f) * dt);
        p.keep = f.fade > 0.0f ? std::exp(-dt / f.fade) : 1.0f;
        const vec3 center = (v.gpu.aabb_lo + v.gpu.aabb_hi) * 0.5f;
        const vec3 half = (v.gpu.aabb_hi - v.gpu.aabb_lo) * 0.5f;
        g_sources.clear();
        g_fields.clear();
        if (steps > 0)
        {
            for (const gpu::FogSource& source : scene.fog_sources)
            {
                const gpu::FogSource wide = widened(source, std::max({cell[0], cell[1], cell[2]}));
                if (reaches(wide.world_to_local, center, half)) { g_sources.push_back(wide); }
            }
            for (const gpu::ForceField& field : f.drag > 0.0f ? fields : std::span<const gpu::ForceField>{})
            {
                if (field.shape == TAU_FORCE_SHAPE_EVERYWHERE || reaches(field.world_to_local, center, half))
                {
                    g_fields.push_back(field);
                }
            }
        }
        p.source_count = static_cast<u32>(g_sources.size());
        p.field_count = static_cast<u32>(g_fields.size());
        if (!g_sources.empty())
        {
            p.sources = upload_frame_data(g_sources.data(), g_sources.size() * sizeof(gpu::FogSource));
        }
        if (!g_fields.empty())
        {
            p.fields = upload_frame_data(g_fields.data(), g_fields.size() * sizeof(gpu::ForceField));
        }

        for (u32 k = 0; k < IMAGES; k++)
        {
            j.images[k] = graph::persistent_image(g, IMAGE_NAMES[k], image_desc(dims, FORMATS[k], FACES[k]), slot);
        }
        if (steps > 0)
        {
            j.speeds = graph::create_image(g, "FogSimSpeeds", image_desc(dims, FORMATS[VELOCITY], 1));
            j.divergence = graph::create_image(g, "FogSimDivergence", image_desc(dims, VK_FORMAT_R16G16_SFLOAT, 0));
            j.between[0] = graph::create_image(g, "FogSimSweep0", image_desc(dims, FORMATS[DENSITY], 0));
            j.between[1] = graph::create_image(g, "FogSimSweep1", image_desc(dims, FORMATS[DENSITY], 0));
        }
        return {true, s.time};
    }

    graph::image_h walls(graph::graph_t& g, u32 slot)
    {
        return graph::persistent_image(g, IMAGE_NAMES[WALLS],
                                       image_desc(g_slots[slot].dims, FORMATS[WALLS], FACES[WALLS]), slot);
    }

    gpu::uint3 cells(u32 slot) { return {g_slots[slot].dims[0], g_slots[slot].dims[1], g_slots[slot].dims[2]}; }

    void build(graph::graph_t& g, const frame::world_targets_t& w, u32 view_hash)
    {
        if (g_jobs.empty()) { return; }
        using graph::access_e;
        g_pass = graph::add_pass(g, "FogSim", &record, pass_t{view_hash, g_iterations}, std::span<const job_t>(g_jobs));
        frame::use_tables(g, g_pass, w);
        for (const job_t& j : g_jobs)
        {
            for (const graph::image_h h : j.images) { graph::use(g, g_pass, h, access_e::STORAGE_READ_WRITE); }
            for (const graph::image_h h : {j.speeds, j.divergence, j.between[0], j.between[1]})
            {
                if (h.valid()) { graph::use(g, g_pass, h, access_e::STORAGE_WRITE); }
            }
        }
    }

    void commit(const graph::graph_t& g)
    {
        if (g_pass.valid() && graph::failed(g, g_pass))
        {
            for (size_t i = 0; i < g_jobs.size(); i++) { g_slots[g_jobs[i].slot] = g_before[i]; }
        }
        g_pass = {};
    }

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::fog_sim
