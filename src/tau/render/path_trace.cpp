#include "path_trace.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace tau::renderer::path_trace
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/path_trace.slang";
        constexpr const char* ACCUM_NAME = "PathTraceAccum";
        constexpr u32 GROUP_SIZE = 8;
        // a window over the 8x8 tiles' 2^32 hashes: a lap traces each pixel once
        constexpr u64 LAP = 1ull << 32;
        // no measure yet: the share a frame traces, safe on any GPU
        constexpr u32 PROBE_SPLIT = 64;
        constexpr u32 MAX_SPLIT = 4096;
        // views timed per frame
        constexpr u32 TIMED_VIEWS = 4;
        constexpr u32 NOT_TIMED = ~0u;

        pipelines::pipeline_h g_pipeline;
        // scenes with fog or glass: the kernel that traces them; with shadow rays through the glass
        pipelines::pipeline_h g_media;
        pipelines::pipeline_h g_glass_shadows;

        // what the sum was traced from: any difference starts it over
        struct key_t
        {
            u32 view_hash = 0;
            u32 width = 0;
            u32 height = 0;
            // view_proj and camera_pos
            std::array<f32, 20> camera = {};
            // the lighting inputs' version
            u64 lighting = 0;
            u64 tables = 0;
            u64 heap = 0;
            u64 casters = 0;
            // the medium as path_trace.slang reads it: the environment's fog, the volumes, the switches
            u64 medium = 0;
            u64 generation = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
            u32 bounces = 0;
            u32 seed = 0;
            path_trace_mode_e mode = path_trace_mode_e::FULL;
            u32 flags = 0;

            bool operator==(const key_t&) const = default;
        };

        // what the trace costs depends on these: any other change keeps the view's measure
        bool same_cost(const key_t& a, const key_t& b)
        {
            return a.width == b.width && a.height == b.height && a.medium == b.medium && a.generation == b.generation &&
                   a.pipeline == b.pipeline && a.bounces == b.bounces && a.mode == b.mode && a.flags == b.flags;
        }

        // a view's sum
        struct state_t
        {
            key_t key;
            // laps over the pixels since the sum started (LAP each): every frame adds its window
            u64 coverage = 0;
            u32 window_start = 0;
            // the whole image's trace at the last measure; 0: none (a probe's share)
            f32 lap_ms = 0.0f;
            // a measure from before the last forget is dropped
            u32 epoch = 0;
            // this frame's window, until commit
            u32 width = 0;
            u64 step = 0;
            graph::pass_h pass;
            stats_t stats;
        };
        history::view_map_t<state_t> g_views;

        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            decals::view_t decals;
            graph::image_h accum;
            graph::image_h out;
            u32 view_hash = 0;
            u32 reset = 0;
            u32 trace = 0;
            u32 max_samples = 0;
            u32 window_start = 0;
            u32 window_width = 0;
            u32 seed = 0;
            u32 bounces = 0;
            u32 mode = 0;
            u32 decal_gi = 0;
            u32 flags = 0;
            pipelines::pipeline_h pipeline;
            // the frame slot and its timer, NOT_TIMED: none
            u32 slot = 0;
            u32 timer = NOT_TIMED;
        };

        // the trace's own GPU time per frame slot and view: what split 0 divides by
        struct timer_t
        {
            u32 view_hash = 0;
            u32 split = 0;
            u32 epoch = 0;
            // both timestamps recorded
            bool written = false;
        };
        VkQueryPool g_queries = VK_NULL_HANDLE;
        f64 g_period_ms = 0.0;
        std::array<std::array<timer_t, TIMED_VIEWS>, MAX_FRAMES_IN_FLIGHT> g_timers = {};
        std::array<u32, MAX_FRAMES_IN_FLIGHT> g_timer_count = {};
        // the frame being built: the last submit's timeline value
        u64 g_built_frame = ~0ull;

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::PathTraceParams params = {
                .lights = light_grid::refs(g, p.lights),
                .decals = decals::refs(g, p.decals),
                .accum = graph::storage_id(g, p.accum),
                .out = graph::storage_id(g, p.out),
                .reset = p.reset,
                .trace = p.trace,
                .max_samples = p.max_samples,
                .seed = p.seed,
                .max_bounces = p.bounces,
                .mode = p.mode,
                .decal_gi = p.decal_gi,
                .flags = p.flags,
                .window_start = p.window_start,
                .window_width = p.window_width,
            };
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_buffer(&params, sizeof(params)).address, 0, 0, 0});
            const u32 query = (p.slot * TIMED_VIEWS + p.timer) * 2;
            if (p.timer != NOT_TIMED)
            {
                vkCmdResetQueryPool(rc.cmd, g_queries, query, 2);
                vkCmdWriteTimestamp(rc.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_queries, query);
            }
            const VkExtent2D extent = graph::extent(g, p.out);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP_SIZE - 1) / GROUP_SIZE,
                          (extent.height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
            if (p.timer != NOT_TIMED)
            {
                vkCmdWriteTimestamp(rc.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_queries, query + 1);
                g_timers[p.slot][p.timer].written = true;
            }
        }

        // the slot's last frame finished before this frame's build: its traces' times, each view's whole-image cost
        void read_timers(u32 slot)
        {
            for (u32 i = 0; i < g_timer_count[slot]; i++)
            {
                const timer_t& t = g_timers[slot][i];
                state_t* st = t.written ? g_views.find(t.view_hash) : nullptr;
                if (!st || st->epoch != t.epoch) { continue; }
                u64 stamps[2] = {};
                if (vkGetQueryPoolResults(ctx.device, g_queries, (slot * TIMED_VIEWS + i) * 2, 2, sizeof(stamps),
                                          stamps, sizeof(u64), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS ||
                    stamps[1] < stamps[0])
                {
                    continue;
                }
                st->lap_ms = static_cast<f32>(static_cast<f64>(stamps[1] - stamps[0]) * g_period_ms * t.split);
            }
            g_timer_count[slot] = 0;
        }

        // what volumetrics.cpp hands the shaders as the medium (FogData without the grid); 0: none
        u64 medium_hash(const render_scene_t& scene, const volumetric_settings_t& set)
        {
            const scene_environment_t& e = scene.environment;
            if (!set.enabled || (e.fog_density <= 0.0f && scene.fog_volumes.empty() && scene.dense_volumes.empty()))
            {
                return 0;
            }
            const f32 env[] = {e.fog_density,    e.fog_falloff,    e.fog_base_height,         e.fog_albedo.x,
                               e.fog_albedo.y,   e.fog_albedo.z,   e.fog_anisotropy,          e.fog_emission.x,
                               e.fog_emission.y, e.fog_emission.z, scene.dir_light.volumetric};
            u64 h = hash_bytes64(hash_string64("medium"), env, sizeof(env));
            h = hash_bytes64(h, scene.fog_volumes.data(), scene.fog_volumes.size() * sizeof(gpu::FogVolume));
            if (scene.dense_volumes.empty()) { return h; }
            // the dense volumes as shaded, their textures and grids as baked
            for (const render_scene_t::dense_volume_t& v : scene.dense_volumes)
            {
                h = hash_bytes64(h, &v.gpu, sizeof(v.gpu));
            }
            const u64 version = volumetrics::media_version();
            return hash_bytes64(h, &version, sizeof(version));
        }

        u32 make_flags(const render_scene_t& scene, const render_debug_t& debug)
        {
            u32 flags = 0;
            if (debug.pt.glass_shadows && !scene.transparent.empty()) { flags |= TAU_PT_GLASS_SHADOWS; }
            if (debug.volumetrics.dir_light) { flags |= TAU_PT_FOG_DIR_LIGHT; }
            if (debug.volumetrics.local_lights) { flags |= TAU_PT_FOG_LOCAL; }
            return flags;
        }

        pipelines::pipeline_h kernel(const render_scene_t& scene, u64 medium, u32 flags)
        {
            if ((flags & TAU_PT_GLASS_SHADOWS) != 0) { return g_glass_shadows; }
            return medium != 0 || !scene.transparent.empty() ? g_media : g_pipeline;
        }

        key_t make_key(const render_scene_t& scene, const view_settings_t& set,
                       const frame::lighting_inputs_t& lighting, u32 view_hash, VkExtent2D extent)
        {
            key_t k;
            k.view_hash = view_hash;
            k.width = extent.width;
            k.height = extent.height;
            if (const gpu::GlobalData* gd = frame::find_view_globals(view_hash))
            {
                std::memcpy(k.camera.data(), &gd->view_proj, sizeof(gd->view_proj));
                std::memcpy(k.camera.data() + 16, &gd->camera_pos, sizeof(gd->camera_pos));
            }
            k.lighting = lighting.version;
            k.tables = table::changes();
            k.heap = material_heap::version();
            k.casters = scene.casters_version;
            k.generation = scene.generation;
            k.medium = medium_hash(scene, set.graphics.volumetrics);
            k.flags = make_flags(scene, set.debug);
            k.pipeline = pipelines::get(kernel(scene, k.medium, k.flags));
            k.bounces = set.debug.pt.bounces;
            k.seed = set.debug.pt.seed;
            k.mode = set.debug.pt.mode;
            return k;
        }
    } // namespace

    void init()
    {
        g_pipeline = pipelines::find(SHADER_PATH, "cs_path_trace");
        g_media = pipelines::find(SHADER_PATH, "cs_path_trace_media");
        g_glass_shadows = pipelines::find(SHADER_PATH, "cs_path_trace_glass_shadows");
        // without timestamps split 0 stays at the probe's share
        if (ctx.properties.limits.timestampComputeAndGraphics && ctx.properties.limits.timestampPeriod > 0.0f)
        {
            const VkQueryPoolCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = MAX_FRAMES_IN_FLIGHT * TIMED_VIEWS * 2,
            };
            if (vkCreateQueryPool(ctx.device, &info, nullptr, &g_queries) != VK_SUCCESS) { g_queries = VK_NULL_HANDLE; }
            g_period_ms = static_cast<f64>(ctx.properties.limits.timestampPeriod) * 1e-6;
        }
    }

    void shutdown()
    {
        g_pipeline = {};
        g_media = {};
        g_glass_shadows = {};
        g_views.clear();
        if (g_queries != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, g_queries, nullptr); }
        g_queries = VK_NULL_HANDLE;
        g_timer_count = {};
        g_built_frame = ~0ull;
    }

    void restart()
    {
        g_views.for_each([](state_t& st) { st.coverage = 0; });
    }

    bool build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const u32 view_hash = t.view.name_hash;
        const bool restart = t.history.restart || t.history.rebased;
        if (!scene || !t.scene_color.valid()) { return false; }
        ZoneScoped;

        const u32 slot = ctx.cur_frame;
        if (const u64 frame = ctx.timeline_value.load(std::memory_order_acquire); frame != g_built_frame)
        {
            g_built_frame = frame;
            if (g_queries != VK_NULL_HANDLE) { read_timers(slot); }
        }

        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const key_t key = make_key(*scene, *t.settings, *w.lighting, view_hash, extent);
        state_t& st = g_views.get(view_hash);
        const bool reset =
            restart || !(key == st.key) || !graph::persistent_alive(g, ACCUM_NAME, view_hash) || st.coverage == 0;
        if (reset)
        {
            // another scene or size: the measure no longer holds
            if (!same_cost(key, st.key))
            {
                st.lap_ms = 0.0f;
                st.epoch++;
            }
            st.key = key;
            st.coverage = 0;
            st.window_start = 0;
            st.stats.resets++;
        }

        const path_trace_settings_t& set = t.settings->debug.pt;
        const u32 max_samples = set.max_samples;
        // pinned, or the measured cost over the budget
        u32 split = set.split;
        if (split == 0)
        {
            split =
                st.lap_ms > 0.0f ? static_cast<u32>(std::ceil(st.lap_ms / std::max(set.frame_ms, 1.0f))) : PROBE_SPLIT;
        }
        split = std::clamp(split, 1u, MAX_SPLIT);
        st.width = split == 1 ? 0u : static_cast<u32>(LAP / split);
        st.step = split == 1 ? LAP : st.width;
        // one lap past the cap: the pixels a window passed over last reach it too
        const bool trace = st.coverage < (static_cast<u64>(max_samples) + 1) * LAP;
        u32 timer = NOT_TIMED;
        if (trace && g_queries != VK_NULL_HANDLE && g_timer_count[slot] < TIMED_VIEWS)
        {
            timer = g_timer_count[slot]++;
            g_timers[slot][timer] = {.view_hash = view_hash, .split = split, .epoch = st.epoch};
        }
        pass_t data = {
            .lights = w.lights,
            .decals = t.decals,
            .accum = graph::persistent_image(g, ACCUM_NAME,
                                             {.format = VK_FORMAT_R32G32B32A32_SFLOAT,
                                              .width = extent.width,
                                              .height = extent.height,
                                              .usage = VK_IMAGE_USAGE_STORAGE_BIT},
                                             view_hash),
            .out = t.scene_color,
            .view_hash = view_hash,
            .reset = reset ? 1u : 0u,
            .trace = trace ? 1u : 0u,
            .max_samples = max_samples,
            .window_start = st.window_start,
            .window_width = st.width,
            .seed = set.seed,
            .bounces = set.bounces,
            .mode = static_cast<u32>(set.mode),
            .decal_gi = w.lighting->decal_lights ? 1u : 0u,
            .flags = key.flags,
            .pipeline = kernel(*scene, key.medium, key.flags),
            .slot = slot,
            .timer = timer,
        };
        if (trace)
        {
            st.coverage += st.step;
            st.window_start += st.width;
        }

        const graph::pass_h pass = graph::add_pass(g, "PathTrace", &record, data);
        st.pass = trace ? pass : graph::pass_h{};
        graph::use(g, pass, data.accum, graph::access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        frame::use_tables(g, pass, w);
        light_grid::use(g, pass, w.lights);
        sky::use(g, pass, w.sky);
        volumetrics::use_media(g, pass);
        if (t.decals.count > 0) { decals::use(g, pass, t.decals); }

        st.stats.valid = true;
        st.stats.samples = static_cast<u32>(std::min<u64>(st.coverage / LAP, max_samples));
        st.stats.max_samples = max_samples;
        st.stats.split = split;
        return true;
    }

    void commit(const graph::graph_t& g)
    {
        g_views.for_each(
            [&g](state_t& st)
            {
                // the same window again: the sum as if the frame had not been
                if (st.pass.valid() && graph::failed(g, st.pass) && st.coverage >= st.step)
                {
                    st.coverage -= st.step;
                    st.window_start -= st.width;
                }
                st.pass = {};
            });
    }

    stats_t stats(u32 view_hash)
    {
        const state_t* st = g_views.find(view_hash);
        return st ? st->stats : stats_t{};
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const stats_t s = stats(view_hash);
        if (!s.valid) { return; }
        out.line("path tracer: {} samples (cap {}), {} resets, 1 / {} of the pixels a frame", s.samples, s.max_samples,
                 s.resets, s.split);
    }
} // namespace tau::renderer::path_trace
