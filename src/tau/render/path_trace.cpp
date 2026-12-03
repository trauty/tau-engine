#include "path_trace.h"

#include "tau/profiling.h"
#include "tau/render/geometry.h"
#include "tau/render/light_grid.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/table.h"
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
            u32_t loads = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
            lighting_settings_t lighting;
            u32_t bounces = 0;
            u32_t seed = 0;
            path_trace_mode_e mode = path_trace_mode_e::FULL;

            bool operator==(const key_t&) const = default;
        };

        struct state_t
        {
            key_t key;
            u32_t samples = 0;
        };
        state_t g_state;
        stats_t g_stats;

        struct pass_t
        {
            frame::targets_t::lights_t lights;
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
            };
            if (!pipelines::bind(rc.cmd, g_pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_buffer(&params, sizeof(params)).address, 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, p.out);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP_SIZE - 1) / GROUP_SIZE,
                          (extent.height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
        }

        key_t make_key(const render_scene_t& scene, u32_t view_hash, VkExtent2D extent)
        {
            const graphics_settings_t& set = settings::get();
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
            k.loads = scene.loads;
            k.pipeline = pipelines::get(g_pipeline);
            k.lighting = set.lighting;
            k.bounces = set.pt.bounces;
            k.seed = set.pt.seed;
            k.mode = set.pt.mode;
            return k;
        }
    } // namespace

    void init() { g_pipeline = pipelines::find(SHADER_PATH, "cs_path_trace"); }

    void shutdown()
    {
        g_pipeline = {};
        g_state = {};
    }

    void restart() { g_state.samples = 0; }

    bool build(graph::graph_t& g, const frame::targets_t& t, const render_scene_t* scene, u32_t view_hash, bool restart)
    {
        if (!scene || !t.scene_color.valid()) { return false; }
        ZoneScoped;

        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const key_t key = make_key(*scene, view_hash, extent);
        const bool reset = restart || !(key == g_state.key) || !graph::persistent_alive(g, ACCUM_NAME, view_hash) ||
                           g_state.samples == 0;
        if (reset)
        {
            g_state.key = key;
            g_state.samples = 0;
            g_stats.resets++;
        }

        const path_trace_settings_t& set = settings::get().pt;
        const u32_t max_samples = std::max(set.max_samples, 1u);
        const bool trace = g_state.samples < max_samples;
        pass_t data = {
            .lights = t.lights,
            .decals = t.decals,
            .accum = graph::persistent_image(
                g, ACCUM_NAME,
                {.format = VK_FORMAT_R32G32B32A32_SFLOAT, .width = extent.width, .height = extent.height}, view_hash),
            .out = t.scene_color,
            .view_hash = view_hash,
            .reset = reset ? 1u : 0u,
            .trace = trace ? 1u : 0u,
            .sample = g_state.samples,
            .seed = set.seed,
            .bounces = set.bounces,
            .mode = static_cast<u32_t>(set.mode),
            .decal_gi = settings::get().lighting.decal_lights ? 1u : 0u,
        };
        if (trace) { g_state.samples++; }

        const graph::pass_h pass = graph::add_pass(g, "PathTrace", &record, data);
        graph::use(g, pass, data.accum, graph::access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, scene::instances(*scene), graph::access_e::STORAGE_READ);
        graph::use(g, pass, geometry::parts(g), graph::access_e::STORAGE_READ);
        graph::use(g, pass, materials::rows(g), graph::access_e::STORAGE_READ);
        light_grid::use(g, pass, t.lights);
        sky::use(g, pass, t.sky);
        if (t.decals.count > 0) { decals::use(g, pass, t.decals); }

        g_stats.valid = true;
        g_stats.samples = g_state.samples;
        g_stats.max_samples = max_samples;
        return true;
    }

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::path_trace
