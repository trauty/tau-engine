#include "path_trace.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace tau::renderer::path_trace
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/path_trace.slang";
        constexpr const char* ACCUM_NAME = "PathTraceAccum";
        constexpr u32_t GROUP_SIZE = 8;

        pipelines::pipeline_h g_pipeline;
        // scenes with fog or glass: the kernel that traces them; with shadow rays through the glass
        pipelines::pipeline_h g_media;
        pipelines::pipeline_h g_glass_shadows;

        // what the sum was traced from: any difference starts it over
        struct key_t
        {
            u32_t view_hash = 0;
            u32_t width = 0;
            u32_t height = 0;
            // view_proj and camera_pos
            std::array<f32, 20> camera = {};
            bool dir_light = false;
            vec3 dir_light_direction;
            vec3 dir_light_color;
            f32 dir_light_cos = 1.0f;
            vec3 sky_radiance;
            f32 sky_rotation = 0.0f;
            u32_t sky_derives = 0;
            u64_t tables = 0;
            u64_t heap = 0;
            u64_t casters = 0;
            // the medium as path_trace.slang reads it: the environment's fog, the volumes, the switches
            u64_t medium = 0;
            u64_t generation = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
            lighting_settings_t lighting;
            lighting_debug_t lighting_debug;
            u32_t bounces = 0;
            u32_t seed = 0;
            path_trace_mode_e mode = path_trace_mode_e::FULL;
            u32_t flags = 0;

            bool operator==(const key_t&) const = default;
        };

        // a view's sum
        struct state_t
        {
            key_t key;
            u32_t samples = 0;
            // this frame's trace, until commit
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
            u32_t view_hash = 0;
            u32_t reset = 0;
            u32_t trace = 0;
            u32_t sample = 0;
            u32_t seed = 0;
            u32_t bounces = 0;
            u32_t mode = 0;
            u32_t decal_gi = 0;
            u32_t flags = 0;
            pipelines::pipeline_h pipeline;
        };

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
                .sample = p.sample,
                .seed = p.seed,
                .max_bounces = p.bounces,
                .mode = p.mode,
                .decal_gi = p.decal_gi,
                .flags = p.flags,
            };
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_buffer(&params, sizeof(params)).address, 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, p.out);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP_SIZE - 1) / GROUP_SIZE,
                          (extent.height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
        }

        u64_t fnv(u64_t h, const void* data, size_t size)
        {
            const u8_t* b = static_cast<const u8_t*>(data);
            for (size_t i = 0; i < size; i++) { h = (h ^ b[i]) * 1099511628211ull; }
            return h;
        }

        // what volumetrics.cpp hands the shaders as the medium (FogData without the grid); 0: none
        u64_t medium_hash(const render_scene_t& scene, const volumetric_settings_t& set)
        {
            const scene_environment_t& e = scene.environment;
            if (!set.enabled || (e.fog_density <= 0.0f && scene.fog_volumes.empty() && scene.dense_volumes.empty()))
            {
                return 0;
            }
            const f32 env[] = {e.fog_density,    e.fog_falloff,    e.fog_base_height,         e.fog_albedo.x,
                               e.fog_albedo.y,   e.fog_albedo.z,   e.fog_anisotropy,          e.fog_emission.x,
                               e.fog_emission.y, e.fog_emission.z, scene.dir_light.volumetric};
            u64_t h = fnv(hash_string64("medium"), env, sizeof(env));
            h = fnv(h, scene.fog_volumes.data(), scene.fog_volumes.size() * sizeof(gpu::FogVolume));
            if (scene.dense_volumes.empty()) { return h; }
            // the dense volumes as shaded, their textures and grids as baked
            for (const render_scene_t::dense_volume_t& v : scene.dense_volumes) { h = fnv(h, &v.gpu, sizeof(v.gpu)); }
            const u64_t version = volumetrics::media_version();
            return fnv(h, &version, sizeof(version));
        }

        u32_t make_flags(const render_scene_t& scene, const render_debug_t& debug)
        {
            u32_t flags = 0;
            if (debug.pt.glass_shadows && !scene.transparent.empty()) { flags |= TAU_PT_GLASS_SHADOWS; }
            if (debug.volumetrics.dir_light) { flags |= TAU_PT_FOG_DIR_LIGHT; }
            if (debug.volumetrics.local_lights) { flags |= TAU_PT_FOG_LOCAL; }
            return flags;
        }

        pipelines::pipeline_h kernel(const render_scene_t& scene, u64_t medium, u32_t flags)
        {
            if ((flags & TAU_PT_GLASS_SHADOWS) != 0) { return g_glass_shadows; }
            return medium != 0 || !scene.transparent.empty() ? g_media : g_pipeline;
        }

        key_t make_key(const render_scene_t& scene, const view_settings_t& set, u32_t view_hash, VkExtent2D extent)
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
            k.dir_light = scene.dir_light.valid;
            k.dir_light_direction = scene.dir_light.direction;
            k.dir_light_color = scene.dir_light.color;
            k.dir_light_cos = scene.dir_light.cos_radius;
            k.sky_radiance = scene.environment.sky_radiance;
            k.sky_rotation = scene.environment.sky_rotation;
            k.sky_derives = sky::stats().derives;
            k.tables = table::changes();
            k.heap = material_heap::version();
            k.casters = scene.casters_version;
            k.generation = scene.generation;
            k.medium = medium_hash(scene, set.graphics.volumetrics);
            k.flags = make_flags(scene, set.debug);
            k.pipeline = pipelines::get(kernel(scene, k.medium, k.flags));
            k.lighting = set.graphics.lighting;
            k.lighting_debug = set.debug.lighting;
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
    }

    void shutdown()
    {
        g_pipeline = {};
        g_media = {};
        g_glass_shadows = {};
        g_views.clear();
    }

    void restart()
    {
        g_views.for_each([](state_t& st) { st.samples = 0; });
    }

    bool build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const u32_t view_hash = t.view.name_hash;
        const bool restart = t.history.restart;
        if (!scene || !t.scene_color.valid()) { return false; }
        ZoneScoped;

        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const key_t key = make_key(*scene, *t.settings, view_hash, extent);
        state_t& st = g_views.get(view_hash);
        const bool reset =
            restart || !(key == st.key) || !graph::persistent_alive(g, ACCUM_NAME, view_hash) || st.samples == 0;
        if (reset)
        {
            st.key = key;
            st.samples = 0;
            st.stats.resets++;
        }

        const path_trace_settings_t& set = t.settings->debug.pt;
        const u32_t max_samples = set.max_samples;
        const bool trace = st.samples < max_samples;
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
            .sample = st.samples,
            .seed = set.seed,
            .bounces = set.bounces,
            .mode = static_cast<u32_t>(set.mode),
            .decal_gi = t.settings->debug.lighting.decal_lights ? 1u : 0u,
            .flags = key.flags,
            .pipeline = kernel(*scene, key.medium, key.flags),
        };
        if (trace) { st.samples++; }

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
        st.stats.samples = st.samples;
        st.stats.max_samples = max_samples;
        return true;
    }

    void commit(const graph::graph_t& g)
    {
        g_views.for_each(
            [&g](state_t& st)
            {
                // the same sample again: the sum as if the frame had not been
                if (st.pass.valid() && graph::failed(g, st.pass) && st.samples > 0) { st.samples--; }
                st.pass = {};
            });
    }

    stats_t stats(u32_t view_hash)
    {
        const state_t* st = g_views.find(view_hash);
        return st ? st->stats : stats_t{};
    }
} // namespace tau::renderer::path_trace
