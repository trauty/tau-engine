#include "volumetrics.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/gi.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace tau::renderer::volumetrics
{
    namespace
    {
        constexpr const char* FROXELS = "engine://assets/shaders/froxels.slang";
        constexpr const char* APPLY = "engine://assets/shaders/fog_apply.slang";
        constexpr const char* LIGHTS = "engine://assets/shaders/fog_lights.slang";
        constexpr const char* DENSE = "engine://assets/shaders/fog_dense.slang";
        constexpr const char* DENSE_HISTORY = "FogDense";
        constexpr const char* DENSE_DEPTH = "FogDenseDepth";
        constexpr const char* DENSE_DENSITY = "FogDenseDensity";
        constexpr const char* DENSE_BRICKS = "FogDenseBricks";
        constexpr const char* DENSE_DIR_T = "FogDenseDirLightT";
        constexpr const char* DENSE_LIGHT_T[TAU_FOG_DENSE_LIGHT_GRIDS] = {"FogDenseLightT0", "FogDenseLightT1",
                                                                          "FogDenseLightT2", "FogDenseLightT3"};
        // the share of density, the bricks' largest, the grids' transmittance
        constexpr VkFormat DENSE_FORMAT = VK_FORMAT_R16_SFLOAT;
        // the fine noise's drift (evolution): upwards
        constexpr vec3 EVOLUTION_DIR = {0.0f, 1.0f, 0.0f};
        // the noise tiles every this many cells
        constexpr f64 NOISE_PERIOD = 256.0;
        static_assert(TAU_FOG_DENSE_LIGHT_GRIDS == sizeof(gpu::FogDenseVolume::light_slots) / sizeof(u32_t));
        constexpr const char* HISTORY = "Froxels";
        constexpr const char* LIGHTS_HISTORY = "FogLights";
        constexpr const char* LIGHTS_DEPTH = "FogLightsDepth";
        constexpr const char* SOURCE = "FroxelSource";
        constexpr VkFormat FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
        // the history's blend per frame at least: 50 frames
        constexpr f32 MIN_BLEND = 0.02f;

        // by the medium (1 / 2: the local lights through it) and the dense volumes (2 / 4: the scene holds some); the
        // light pass by the near-light taps (1) too
        pipelines::pipeline_h g_gi[4];
        pipelines::pipeline_h g_light[8];
        pipelines::pipeline_h g_integrate;
        // without / with the march's dense volumes
        pipelines::pipeline_h g_lights[2];
        pipelines::pipeline_h g_apply;
        pipelines::pipeline_h g_bake;
        pipelines::pipeline_h g_bricks;
        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_march;

        // a dense volume's textures (density, bricks) and grids (its lights' transmittance through it)
        struct dense_images_t
        {
            graph::image_h density;
            graph::image_h bricks;
            graph::image_h dir_t;
            graph::image_h light_t[TAU_FOG_DENSE_LIGHT_GRIDS];
        };

        enum class dense_job_e : u8_t
        {
            BAKE,
            BRICKS,
            GRID,
        };

        // a dispatch of the dense passes: the params but the image ids, which are taken when recorded
        struct dense_job_t
        {
            dense_job_e kind = dense_job_e::BAKE;
            gpu::FogDenseBakeParams params = {};
            graph::image_h out;
            graph::image_h in;
            // its dense slot; a grid's light grid, ~0u: the directional light's
            u32_t slot = 0;
            u32_t grid = ~0u;
        };
        // this frame's, from begin
        struct frame_t
        {
            bool medium = false;
            bool grid = false;
            gpu::FogData data = {};
            std::vector<gpu::FogVolume> volumes;
            // per light slot, FogData.light_media
            std::vector<u32_t> light_media;
            // the slots of the lights scattering per pixel (fog_lights.slang) in the main view
            std::vector<u32_t> pixel_lights;
            // the dense volumes (FogData.dense, the scene's order), their images, per light slot the dense volumes
            // it reaches (FogData.light_dense), this frame's dense dispatches
            std::vector<gpu::FogDenseVolume> dense;
            std::vector<dense_images_t> dense_images;
            std::vector<u32_t> light_dense;
            std::vector<dense_job_t> dense_jobs;
            // a dense volume touches the main view's frustum
            bool dense_in_view = false;
            bool lights_in_medium = false;
            u32_t view_hash = 0;
            VkExtent2D extent{};
            // the history's: valid (last frame's at the same dims), its blend
            bool hist_valid = false;
            f32 blend = 1.0f;
            u32_t flags = 0;
            graph::image_h hist_in;
            // the froxels' GI source as written this frame (build)
            graph::image_h source;
            // data's lists uploaded (fill_globals' first view)
            bool lists = false;
            // the uploaded FogData of the grid's view and of the others (the medium only), 0 until fill_globals
            VkDeviceAddress address = 0;
            VkDeviceAddress medium_address = 0;
        };
        frame_t g_frame;

        // what last frame left
        struct state_t
        {
            // the view whose grid is allocated, 0: none
            u32_t view_hash = 0;
            u32_t dims[3] = {};
            u64_t frame = ~0ull;
            // the source holds that frame's
            bool source = false;
            u32_t history_frames = 0;
            // last frame's per-pixel lights' and march's scale
            u32_t pixel_scale = 2;
            u32_t dense_scale = 2;
        };
        state_t g_state;
        stats_t g_stats;

        // a dense volume's resources, following the scene's volume by key
        struct dense_slot_t
        {
            // 0: free
            u64_t key = 0;
            // the bake's inputs and offsets as last baked; 0: never
            u64_t hash = 0;
            vec3 wind_offset = {};
            vec3 detail_offset = {};
            // the directional light's direction its grid was built for
            vec3 dir = {};
            bool dir_built = false;
            // a local light's grid: its slot (~0u: none), position and radius as built
            struct light_grid_t
            {
                u32_t slot = ~0u;
                vec4 key = {};
                bool built = false;
            } lights[TAU_FOG_DENSE_LIGHT_GRIDS];
        };
        std::vector<dense_slot_t> g_dense;
        // the dense volumes' clock (seconds, while animated)
        f64 g_dense_time = 0.0;
        u64_t g_media_version = 1;

        graph::image_desc_t grid_desc(u32_t x, u32_t y, u32_t z)
        {
            return {.format = FORMAT,
                    .width = x,
                    .height = y,
                    .depth = z,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        }

        u32_t gi_dim(u32_t n) { return (n + TAU_FROXEL_GI_DIV - 1) / TAU_FROXEL_GI_DIV; }

        // a sphere touching the view's frustum (left, right, bottom, top, near), no view: true
        bool seen(const frame::render_view_t* view, vec3 c, f32 r)
        {
            if (!view) { return true; }
            const mat4& m = view->view_proj;
            const auto row = [&](int i) { return vec4{m[0][i], m[1][i], m[2][i], m[3][i]}; };
            for (const vec4& p : {row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1), row(3) - row(2)})
            {
                if (dot(p.xyz(), c) + p.w < -r * length(p.xyz())) { return false; }
            }
            return true;
        }

        // the squared distance from p to the box lo..hi
        f32 box_distance2(const vec3& p, const vec3& lo, const vec3& hi)
        {
            f32 d2 = 0.0f;
            for (int a = 0; a < 3; a++)
            {
                const f32 d = p[a] - std::clamp(p[a], lo[a], hi[a]);
                d2 += d * d;
            }
            return d2;
        }

        // each light slot's volumes and dense volumes: those whose bounds its range sphere reaches (every point it
        // lights lies inside it, so the segment towards it crosses no other). Returns the lights among them the view
        // can see lit: their sphere touches its frustum
        u32_t light_media(const render_scene_t& scene, const frame::render_view_t* view, std::vector<u32_t>& out,
                          std::vector<u32_t>& dense)
        {
            u32_t in_view = 0;
            table::table_t& lights = const_cast<table::table_t&>(scene.lights);
            out.assign(std::max(lights.slots, 1u), 0u);
            dense.assign(std::max(lights.slots, 1u), 0u);
            for (u32_t slot = 0; slot < lights.slots; slot++)
            {
                const gpu::Light& l = *static_cast<const gpu::Light*>(table::row(lights, 0, slot));
                if (!(l.range > 0.0f)) { continue; }
                const f32 r2 = l.range * l.range;
                for (u32_t i = 0; i < scene.fog_volumes.size(); i++)
                {
                    const gpu::FogVolume& v = scene.fog_volumes[i];
                    if (box_distance2(l.position, v.aabb_lo, v.aabb_hi) <= r2) { out[slot] |= 1u << std::min(i, 31u); }
                }
                for (u32_t i = 0; i < scene.dense_volumes.size(); i++)
                {
                    const gpu::FogDenseVolume& v = scene.dense_volumes[i].gpu;
                    if (box_distance2(l.position, v.aabb_lo, v.aabb_hi) <= r2) { dense[slot] |= 1u << i; }
                }
                if ((out[slot] != 0 || dense[slot] != 0) && seen(view, l.position, l.range)) { in_view++; }
            }
            return in_view;
        }

        // the lights scattering per pixel (opted in, or all): scattering at all, their range touching the view's
        // frustum and reaching into the medium (the height fog: everywhere, else a volume: light_media; a dense volume
        // only while the march does not take them: light_dense); slots below the grid's count (0: local lights off)
        void pixel_lights(const render_scene_t& scene, const frame::render_view_t& view, bool height, bool all,
                          bool dense, u32_t count, std::vector<u32_t>& out)
        {
            out.clear();
            table::table_t& lights = const_cast<table::table_t&>(scene.lights);
            for (u32_t slot = 0; slot < std::min(lights.slots, count); slot++)
            {
                const gpu::Light& l = *static_cast<const gpu::Light*>(table::row(lights, 0, slot));
                const gpu::LightShape& shape = *static_cast<const gpu::LightShape*>(table::row(lights, 1, slot));
                if (!(l.range > 0.0f) || !(shape.volumetric > 0.0f)) { continue; }
                if (!all && (l.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) == 0) { continue; }
                const bool media = (slot < g_frame.light_media.size() && g_frame.light_media[slot] != 0) ||
                                   (dense && slot < g_frame.light_dense.size() && g_frame.light_dense[slot] != 0);
                if (!height && !media) { continue; }
                if (!seen(&view, l.position, l.range)) { continue; }
                out.push_back(slot);
            }
        }

        // the columns' cell count at 16:9 (160: 160 x 90) at any aspect, split by it; at most a cell per 4 px
        void grid_xy(u32_t columns, VkExtent2D extent, u32_t& x, u32_t& y)
        {
            const f64 c = static_cast<f64>(columns);
            const f64 cells = c * std::round(c * 9.0 / 16.0);
            const f64 aspect = static_cast<f64>(extent.width) / static_cast<f64>(extent.height);
            const auto axis = [](f64 v, u32_t pixels)
            { return std::clamp(static_cast<u32_t>(std::lround(v)), 1u, std::min(512u, (pixels + 3) / 4)); };
            x = axis(std::sqrt(cells * aspect), extent.width);
            y = axis(std::sqrt(cells / aspect), extent.height);
        }

        void release_slot_image(graph::graph_t& g, const char* name, u32_t slot)
        {
            if (graph::persistent_alive(g, name, slot)) { graph::release_persistent(g, name, slot); }
        }

        void release_dense_slot(graph::graph_t& g, u32_t slot)
        {
            release_slot_image(g, DENSE_DENSITY, slot);
            release_slot_image(g, DENSE_BRICKS, slot);
            release_slot_image(g, DENSE_DIR_T, slot);
            for (const char* name : DENSE_LIGHT_T) { release_slot_image(g, name, slot); }
            g_dense[slot] = {};
        }

        void release_dense(graph::graph_t& g)
        {
            for (u32_t i = 0; i < g_dense.size(); i++)
            {
                if (g_dense[i].key != 0) { release_dense_slot(g, i); }
            }
            g_dense.clear();
        }

        void release(graph::graph_t& g)
        {
            if (g_state.view_hash == 0) { return; }
            const u32_t key = g_state.view_hash;
            if (graph::persistent_alive(g, SOURCE, key)) { graph::release_persistent(g, SOURCE, key); }
            g_state = {};
        }

        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            graph::image_h hist_in;
            graph::image_h lit;
            graph::image_h integrated;
            graph::image_h gi_sh[3];
            graph::image_h source;
            f32 blend = 1.0f;
            u32_t flags = 0;
            u32_t near_taps = 1;
            bool medium = false;
            // the scene holds dense volumes
            bool dense = false;
            u32_t dims[3] = {};
            u32_t view_hash = 0;
        };

        void dispatch(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, u32_t x, u32_t y,
                      u32_t z)
        {
            const graph::graph_t& g = *rc.graph;
            gpu::FroxelParams p = {};
            if (d.lights.count > 0) { p.lights = light_grid::refs(g, d.lights); }
            p.hist_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_in) : 0u;
            p.hist_out = graph::storage_id(g, d.lit);
            // the passes share these: one a view culls has no id
            const auto id = [&g](graph::image_h h) { return graph::realized(g, h) ? graph::storage_id(g, h) : 0u; };
            p.integrated = id(d.integrated);
            for (u32_t c = 0; c < 3; c++) { p.sh_out[c] = id(d.gi_sh[c]); }
            p.source_out = id(d.source);
            p.blend = d.blend;
            p.flags = d.flags;
            p.near_taps = d.near_taps;
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (x + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP,
                          (y + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP, z);
        }

        void record_gi(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_gi[(d.medium ? 1 : 0) | (d.dense ? 2 : 0)], d, gi_dim(d.dims[0]), gi_dim(d.dims[1]),
                     gi_dim(d.dims[2]));
        }

        void record_light(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const u32_t k = (d.near_taps > 1 ? 1 : 0) | (d.medium ? 2 : 0) | (d.dense ? 4 : 0);
            dispatch(rc, g_light[k], d, d.dims[0], d.dims[1], d.dims[2]);
        }

        void record_integrate(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_integrate, d, d.dims[0], d.dims[1], 1);
        }

        struct lights_t
        {
            frame::world_targets_t::lights_t lights;
            graph::image_h depth;
            graph::image_h hist_in;
            graph::image_h hist_depth_in;
            graph::image_h out;
            graph::image_h depth_out;
            u32_t scale = 2;
            u32_t samples = 8;
            f32 blend = 1.0f;
            u32_t size[2] = {};
            u32_t view_hash = 0;
            // the per-pixel lights' slots
            VkDeviceAddress list = 0;
            u32_t count = 0;
            // the scene holds dense volumes (fog_lights.slang's dense kernel)
            bool dense = false;
        };

        void record_lights(const graph::record_ctx_t& rc, const void* data)
        {
            const lights_t& d = *static_cast<const lights_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::LightRefs refs = light_grid::refs(g, d.lights);
            gpu::FogLightsParams p = {};
            p.lights = refs.lights;
            p.shapes = refs.shapes;
            p.list = d.list;
            p.count = d.count;
            p.depth = graph::sampled_id(g, d.depth);
            p.hist_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_in) : 0u;
            p.hist_depth_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_depth_in) : 0u;
            p.out = graph::storage_id(g, d.out);
            p.depth_out = graph::storage_id(g, d.depth_out);
            p.scale = d.scale;
            p.samples = d.samples;
            p.blend = d.blend;
            p.size = {d.size[0], d.size[1]};
            if (!pipelines::bind(rc, g_lights[d.dense ? 1 : 0], frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.size[0] + TAU_FOG_LIGHTS_GROUP - 1) / TAU_FOG_LIGHTS_GROUP,
                          (d.size[1] + TAU_FOG_LIGHTS_GROUP - 1) / TAU_FOG_LIGHTS_GROUP, 1);
        }

        struct apply_t
        {
            graph::image_h in;
            graph::image_h out;
            graph::image_h depth;
            u32_t view = 0;
            VkExtent2D extent{};
            u32_t view_hash = 0;
        };

        void record_apply(const graph::record_ctx_t& rc, const void* data)
        {
            const apply_t& d = *static_cast<const apply_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::FogApplyParams p = {.in_color = graph::storage_id(g, d.in),
                                           .out_color = graph::storage_id(g, d.out),
                                           .depth = graph::sampled_id(g, d.depth),
                                           .view = d.view};
            if (!pipelines::bind(rc, g_apply, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.extent.width + 7) / 8, (d.extent.height + 7) / 8, 1);
        }
        // its jobs after it (graph::pass_list)
        struct dense_pass_t
        {
            dense_job_e kind = dense_job_e::BAKE;
            u32_t view_hash = 0;
        };

        void record_dense(const graph::record_ctx_t& rc, const void* data)
        {
            const dense_pass_t& d = *static_cast<const dense_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const pipelines::pipeline_h pipeline =
                d.kind == dense_job_e::BAKE ? g_bake : (d.kind == dense_job_e::BRICKS ? g_bricks : g_grid);
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            for (const dense_job_t& job : graph::pass_list<dense_pass_t, dense_job_t>(data))
            {
                gpu::FogDenseBakeParams p = job.params;
                p.out = graph::storage_id(g, job.out);
                p.density = job.in.valid() ? graph::sampled_id(g, job.in) : 0u;
                pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
                const gpu::uint3 n = d.kind == dense_job_e::BAKE ? p.dims : p.out_dims;
                constexpr u32_t G = TAU_FOG_DENSE_BAKE_GROUP;
                vkCmdDispatch(rc.cmd, (n.x + G - 1) / G, (n.y + G - 1) / G, (n.z + G - 1) / G);
            }
        }

        graph::image_desc_t dense_desc(u32_t x, u32_t y, u32_t z)
        {
            return {.format = DENSE_FORMAT,
                    .width = x,
                    .height = y,
                    .depth = z,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        }

        // a light's grid's texels per axis: the voxels / div, at least 8 (the voxels where fewer), at most most
        u32_t grid_dim(u32_t n, u32_t div, u32_t most)
        { return std::clamp((n + div - 1) / div, std::min(n, 8u), most); }

        // the offsets modulo the noise's period, in noise cells
        vec3 wrap_offset(const vec3& velocity, f64 time, f32 frequency)
        {
            vec3 o;
            for (int a = 0; a < 3; a++)
            {
                o[a] = static_cast<f32>(
                    std::fmod(static_cast<f64>(velocity[a]) * time * static_cast<f64>(frequency), NOISE_PERIOD));
            }
            return o;
        }

        // the light reaching into a dense volume that matters most for its grids: the brighter and the nearer
        f32 light_weight(const gpu::Light& l, const gpu::FogDenseVolume& v)
        {
            const f32 lum = 0.2126f * l.color.x + 0.7152f * l.color.y + 0.0722f * l.color.z;
            return lum / std::max(box_distance2(l.position, v.aabb_lo, v.aabb_hi), 0.25f);
        }

        // the dense volumes' slots follow the scene's by key: baked when new, changed or animated, their grids built
        // when the volume was baked or their light changed; this frame's dispatches into g_frame.dense_jobs
        void dense_begin(graph::graph_t& g, const render_scene_t& scene, const frame::render_view_t& view,
                         const view_settings_t& set, const frame::lighting_inputs_t& lighting)
        {
            using graph::access_e;
            const volumetric_settings_t& s = set.graphics.volumetrics;
            if (scene.dense_volumes.empty())
            {
                release_dense(g);
                return;
            }
            if (set.debug.volumetrics.dense_animate) { g_dense_time += static_cast<f64>(frame::frame_dt()); }
            const u32_t n = static_cast<u32_t>(scene.dense_volumes.size());
            std::vector<u32_t> slots(n, ~0u);
            std::vector<u8_t> kept(g_dense.size(), 0);
            for (u32_t i = 0; i < n; i++)
            {
                const u64_t key = scene.dense_volumes[i].key;
                u32_t slot = ~0u;
                u32_t free = ~0u;
                for (u32_t k = 0; k < g_dense.size(); k++)
                {
                    if (g_dense[k].key == key && !kept[k]) { slot = k; }
                    if (g_dense[k].key == 0 && free == ~0u) { free = k; }
                }
                if (slot == ~0u)
                {
                    if (free == ~0u)
                    {
                        free = static_cast<u32_t>(g_dense.size());
                        g_dense.emplace_back();
                        kept.push_back(0);
                    }
                    slot = free;
                    g_dense[slot] = {};
                    g_dense[slot].key = key;
                }
                kept[slot] = 1;
                slots[i] = slot;
            }
            for (u32_t k = 0; k < g_dense.size(); k++)
            {
                if (!kept[k] && g_dense[k].key != 0) { release_dense_slot(g, k); }
            }

            table::table_t& lights = const_cast<table::table_t&>(scene.lights);
            const u32_t grids = s.dense_light_grids;
            const bool dir_light = lighting.dir_light;
            g_frame.dense.resize(n);
            g_frame.dense_images.assign(n, {});
            bool changed = false;
            for (u32_t i = 0; i < n; i++)
            {
                const render_scene_t::dense_volume_t& in = scene.dense_volumes[i];
                dense_slot_t& st = g_dense[slots[i]];
                gpu::FogDenseVolume& out = g_frame.dense[i];
                dense_images_t& im = g_frame.dense_images[i];
                out = in.gpu;
                out.dir_light_t = 0;
                std::fill_n(out.light_slots, TAU_FOG_DENSE_LIGHT_GRIDS, ~0u);
                std::fill_n(out.light_t, TAU_FOG_DENSE_LIGHT_GRIDS, 0u);
                if (seen(&view, (in.gpu.aabb_lo + in.gpu.aabb_hi) * 0.5f,
                         length(in.gpu.aabb_hi - in.gpu.aabb_lo) * 0.5f))
                {
                    g_frame.dense_in_view = true;
                }

                const u32_t slot = slots[i];
                const bool alive =
                    graph::persistent_alive(g, DENSE_DENSITY, slot) && graph::persistent_alive(g, DENSE_BRICKS, slot);
                im.density =
                    graph::persistent_image(g, DENSE_DENSITY, dense_desc(in.dims[0], in.dims[1], in.dims[2]), slot);
                const u32_t bd[3] = {(in.dims[0] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK,
                                     (in.dims[1] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK,
                                     (in.dims[2] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK};
                im.bricks = graph::persistent_image(g, DENSE_BRICKS, dense_desc(bd[0], bd[1], bd[2]), slot);
                g_stats.dense_bytes +=
                    2ull * (u64_t(in.dims[0]) * in.dims[1] * in.dims[2] + u64_t(bd[0]) * bd[1] * bd[2]);

                // the bake: new, changed or its noise moved
                const bool noise = in.frequency > 0.0f && in.amount > 0.0f;
                const vec3 wind = noise ? wrap_offset(in.wind, g_dense_time, in.frequency) : vec3{};
                const vec3 detail =
                    noise ? wrap_offset(EVOLUTION_DIR * in.evolution, g_dense_time, in.frequency) : vec3{};
                const bool bake = !alive || st.hash != in.hash ||
                                  std::memcmp(&st.wind_offset, &wind, sizeof(vec3)) != 0 ||
                                  std::memcmp(&st.detail_offset, &detail, sizeof(vec3)) != 0;
                gpu::FogDenseBakeParams base = {};
                for (int r = 0; r < 3; r++)
                {
                    base.local_to_world[r] = {in.box_to_world[0][r], in.box_to_world[1][r], in.box_to_world[2][r],
                                              in.box_to_world[3][r]};
                }
                base.dims = {in.dims[0], in.dims[1], in.dims[2]};
                base.volume = i;
                if (bake)
                {
                    dense_job_t job;
                    job.kind = dense_job_e::BAKE;
                    job.slot = slot;
                    job.params = base;
                    job.params.wind_offset = wind;
                    job.params.frequency = in.frequency;
                    job.params.detail_offset = detail;
                    job.params.amount = in.amount;
                    job.params.shape = in.shape;
                    job.params.edge = in.edge;
                    job.params.coverage = in.coverage;
                    job.params.detail = in.detail;
                    job.params.height_gradient = in.height_gradient;
                    job.params.octaves = in.octaves;
                    job.out = im.density;
                    g_frame.dense_jobs.push_back(job);
                    job.kind = dense_job_e::BRICKS;
                    job.params = base;
                    job.params.out_dims = {bd[0], bd[1], bd[2]};
                    job.out = im.bricks;
                    job.in = im.density;
                    g_frame.dense_jobs.push_back(job);
                    st.hash = in.hash;
                    st.wind_offset = wind;
                    st.detail_offset = detail;
                    g_stats.dense_baked++;
                    changed = true;
                }

                // the directional light's grid
                if (dir_light)
                {
                    const u32_t gd[3] = {grid_dim(in.dims[0], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS),
                                         grid_dim(in.dims[1], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS),
                                         grid_dim(in.dims[2], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS)};
                    const bool grid_alive = graph::persistent_alive(g, DENSE_DIR_T, slot);
                    im.dir_t = graph::persistent_image(g, DENSE_DIR_T, dense_desc(gd[0], gd[1], gd[2]), slot);
                    g_stats.dense_bytes += 2ull * gd[0] * gd[1] * gd[2];
                    const vec3 dir = lighting.dir_light_direction;
                    if (bake || !grid_alive || !st.dir_built || std::memcmp(&st.dir, &dir, sizeof(vec3)) != 0)
                    {
                        dense_job_t job;
                        job.kind = dense_job_e::GRID;
                        job.slot = slot;
                        job.params = base;
                        job.params.light = ~0u;
                        job.params.out_dims = {gd[0], gd[1], gd[2]};
                        job.out = im.dir_t;
                        job.in = im.density;
                        g_frame.dense_jobs.push_back(job);
                        st.dir = dir;
                        st.dir_built = true;
                        g_stats.dense_grids++;
                        changed = true;
                    }
                }
                else
                {
                    st.dir_built = false;
                    release_slot_image(g, DENSE_DIR_T, slot);
                }

                // the local lights reaching it that matter most keep or get a grid
                struct pick_t
                {
                    u32_t slot;
                    f32 weight;
                };
                std::vector<pick_t> picks;
                for (u32_t l = 0; l < lights.slots && grids > 0; l++)
                {
                    if (l >= g_frame.light_dense.size() || (g_frame.light_dense[l] & (1u << i)) == 0) { continue; }
                    const gpu::Light& light = *static_cast<const gpu::Light*>(table::row(lights, 0, l));
                    picks.push_back({l, light_weight(light, in.gpu)});
                }
                std::sort(picks.begin(), picks.end(),
                          [](const pick_t& a, const pick_t& b) { return a.weight > b.weight; });
                if (picks.size() > grids) { picks.resize(grids); }
                bool taken[TAU_FOG_DENSE_LIGHT_GRIDS] = {};
                std::vector<u32_t> fresh;
                for (const pick_t& pk : picks)
                {
                    bool has = false;
                    for (u32_t k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                    {
                        if (st.lights[k].slot == pk.slot)
                        {
                            taken[k] = has = true;
                            break;
                        }
                    }
                    if (!has) { fresh.push_back(pk.slot); }
                }
                for (u32_t k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                {
                    if (taken[k]) { continue; }
                    st.lights[k] = {};
                    if (!fresh.empty())
                    {
                        st.lights[k].slot = fresh.back();
                        fresh.pop_back();
                        taken[k] = true;
                    }
                    else
                    {
                        release_slot_image(g, DENSE_LIGHT_T[k], slot);
                    }
                }
                for (u32_t k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                {
                    dense_slot_t::light_grid_t& lg = st.lights[k];
                    if (lg.slot == ~0u) { continue; }
                    const gpu::Light& light = *static_cast<const gpu::Light*>(table::row(lights, 0, lg.slot));
                    const u32_t gd[3] = {grid_dim(in.dims[0], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS),
                                         grid_dim(in.dims[1], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS),
                                         grid_dim(in.dims[2], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS)};
                    const char* name = DENSE_LIGHT_T[k];
                    const bool grid_alive = graph::persistent_alive(g, name, slot);
                    im.light_t[k] = graph::persistent_image(g, name, dense_desc(gd[0], gd[1], gd[2]), slot);
                    g_stats.dense_bytes += 2ull * gd[0] * gd[1] * gd[2];
                    // what the grid's segments depend on: the light's position and emitting sphere
                    const vec4 key = {light.position.x, light.position.y, light.position.z, light.radius};
                    if (bake || !grid_alive || !lg.built || std::memcmp(&lg.key, &key, sizeof(vec4)) != 0)
                    {
                        dense_job_t job;
                        job.kind = dense_job_e::GRID;
                        job.slot = slot;
                        job.grid = k;
                        job.params = base;
                        job.params.light = lg.slot;
                        job.params.light_pos = light.position;
                        job.params.light_radius = light.radius;
                        job.params.out_dims = {gd[0], gd[1], gd[2]};
                        job.out = im.light_t[k];
                        job.in = im.density;
                        g_frame.dense_jobs.push_back(job);
                        lg.key = key;
                        lg.built = true;
                        g_stats.dense_grids++;
                        changed = true;
                    }
                    out.light_slots[k] = lg.slot;
                }
            }
            if (changed) { g_media_version++; }
            g_stats.dense = n;

            // the bakes, then their bricks, then the grids (each reads its volume's density)
            const dense_pass_t pass_data[3] = {
                {dense_job_e::BAKE,   view.name_hash},
                {dense_job_e::BRICKS, view.name_hash},
                {dense_job_e::GRID,   view.name_hash}
            };
            static constexpr const char* NAMES[3] = {"FogDenseBake", "FogDenseBricks", "FogDenseGrids"};
            std::vector<u32_t> read;
            std::vector<dense_job_t> jobs;
            for (u32_t k = 0; k < 3; k++)
            {
                jobs.clear();
                for (const dense_job_t& job : g_frame.dense_jobs)
                {
                    if (job.kind == pass_data[k].kind) { jobs.push_back(job); }
                }
                if (jobs.empty()) { continue; }
                const graph::pass_h pass =
                    graph::add_pass(g, NAMES[k], &record_dense, pass_data[k], std::span<const dense_job_t>(jobs));
                read.clear();
                for (const dense_job_t& job : jobs)
                {
                    graph::use(g, pass, job.out, access_e::STORAGE_WRITE);
                    // a volume's grids read its density once
                    if (job.in.valid() && std::find(read.begin(), read.end(), job.in.index) == read.end())
                    {
                        graph::use(g, pass, job.in, access_e::SAMPLED);
                        read.push_back(job.in.index);
                    }
                }
            }
        }
    } // namespace

    void init()
    {
        g_gi[0] = pipelines::find(FROXELS, "cs_froxel_gi");
        g_gi[1] = pipelines::find(FROXELS, "cs_froxel_gi_medium");
        g_gi[2] = pipelines::find(FROXELS, "cs_froxel_gi_dense");
        g_gi[3] = pipelines::find(FROXELS, "cs_froxel_gi_medium_dense");
        for (u32_t k = 0; k < 8; k++)
        {
            const std::string name = std::string("cs_froxel_light") + ((k & 1) ? "_near" : "") +
                                     ((k & 2) ? "_medium" : "") + ((k & 4) ? "_dense" : "");
            g_light[k] = pipelines::find(FROXELS, name.c_str());
        }
        g_integrate = pipelines::find(FROXELS, "cs_froxel_integrate");
        g_lights[0] = pipelines::find(LIGHTS, "cs_fog_lights");
        g_lights[1] = pipelines::find(LIGHTS, "cs_fog_lights_dense");
        g_apply = pipelines::find(APPLY, "cs_fog_apply");
        g_bake = pipelines::find(DENSE, "cs_dense_bake");
        g_bricks = pipelines::find(DENSE, "cs_dense_bricks");
        g_grid = pipelines::find(DENSE, "cs_dense_grid");
        g_march = pipelines::find(DENSE, "cs_dense_march");
    }

    void shutdown()
    {
        for (pipelines::pipeline_h& h : g_gi) { h = {}; }
        for (pipelines::pipeline_h& h : g_light) { h = {}; }
        g_integrate = {};
        for (pipelines::pipeline_h& h : g_lights) { h = {}; }
        g_apply = {};
        g_bake = {};
        g_bricks = {};
        g_grid = {};
        g_march = {};
        g_frame = {};
        g_state = {};
        g_stats = {};
        g_dense.clear();
        g_dense_time = 0.0;
    }

    void restart() { g_dense_time = 0.0; }

    void begin(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const frame::render_view_t* view = &t.view;
        t.fog = {};
        g_frame = {};
        g_stats = {};
        const volumetric_settings_t& s = w.settings->graphics.volumetrics;
        const volumetric_debug_t& debug = w.settings->debug.volumetrics;
        if (!scene || !s.enabled ||
            (scene->environment.fog_density <= 0.0f && scene->fog_volumes.empty() && scene->dense_volumes.empty()))
        {
            release(g);
            release_dense(g);
            return;
        }
        ZoneScoped;
        const scene_environment_t& env = scene->environment;
        g_frame.medium = true;
        g_frame.volumes = scene->fog_volumes;
        // the medium kernels where some light the view sees lit reaches into it (the height fog: everywhere); the
        // per-pixel lights clip their rays to the volumes they reach
        u32_t in_view = 0;
        const bool has_view = view && view->extent.width > 0 && view->extent.height > 0;
        // without a view no dense volume is baked: the medium leaves them out this frame
        const bool dense = has_view && !scene->dense_volumes.empty();
        if ((s.light_transmittance || s.per_pixel != volumetric_pixel_e::OFF) && (!scene->fog_volumes.empty() || dense))
        {
            in_view = light_media(*scene, has_view ? view : nullptr, g_frame.light_media, g_frame.light_dense);
        }
        if (!dense) { g_frame.light_dense.clear(); }
        for (u32_t i = 0; i < std::max(g_frame.light_media.size(), g_frame.light_dense.size()); i++)
        {
            const bool media = i < g_frame.light_media.size() && g_frame.light_media[i] != 0;
            const bool dense_media = i < g_frame.light_dense.size() && g_frame.light_dense[i] != 0;
            g_stats.lights_in_volumes += media || dense_media ? 1u : 0u;
        }
        g_frame.lights_in_medium = s.light_transmittance && (env.fog_density > 0.0f || in_view > 0);
        g_stats.lights_in_medium = g_frame.lights_in_medium;
        gpu::FogData& d = g_frame.data;
        d.albedo = env.fog_albedo;
        d.density = env.fog_density;
        d.emission = env.fog_emission;
        d.falloff = env.fog_falloff;
        d.base_height = env.fog_base_height;
        d.anisotropy = env.fog_anisotropy;
        d.volume_count = static_cast<u32_t>(g_frame.volumes.size());
        d.dir_light_volumetric = scene->dir_light.volumetric;
        d.flags = (debug.gi_rays ? TAU_FOG_RAYS : 0u) | (s.beyond ? TAU_FOG_BEYOND : 0u) |
                  (s.smooth ? TAU_FOG_SMOOTH : 0u) | (s.light_transmittance ? TAU_FOG_LIGHT_T : 0u);
        g_stats.medium = true;
        g_stats.volumes = d.volume_count;
        if (!has_view)
        {
            release(g);
            return;
        }
        dense_begin(g, *scene, *view, *w.settings, *w.lighting);
        d.dense_count = static_cast<u32_t>(g_frame.dense.size());

        u32_t x = 0;
        u32_t y = 0;
        grid_xy(s.columns, view->extent, x, y);
        const u32_t z = s.slices;
        if (g_state.view_hash != 0 && g_state.view_hash != view->name_hash) { release(g); }
        const bool same = g_state.view_hash == view->name_hash && g_state.dims[0] == x && g_state.dims[1] == y &&
                          g_state.dims[2] == z;
        const u64_t now = frame::frame_number();
        const bool consecutive = same && g_state.frame + 1 == now;

        const history::pair_t hist = history::persistent_pair(g, t.history, HISTORY, grid_desc(x, y, z));
        t.fog.lit = hist.current;
        t.fog.source = graph::persistent_image(g, SOURCE, grid_desc(gi_dim(x), gi_dim(y), gi_dim(z)), view->name_hash);
        t.fog.grid = true;
        g_frame.grid = true;
        g_frame.view_hash = view->name_hash;
        g_frame.extent = view->extent;
        // a cut, a load, a resize: the history and last frame's source start over
        g_frame.hist_valid = hist.valid;
        if (g_frame.hist_valid && s.history > 0.0f)
        {
            g_frame.hist_in = hist.previous;
            g_frame.blend = std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f);
        }
        g_frame.flags = (debug.dir_light ? TAU_FROXEL_DIR_LIGHT : 0u) | (debug.local_lights ? TAU_FROXEL_LOCAL : 0u) |
                        (debug.gi ? TAU_FROXEL_GI : 0u);
        // the lights scattering per pixel leave the froxels' light pass (their GI source keeps them)
        if (s.per_pixel != volumetric_pixel_e::OFF && debug.local_lights)
        {
            pixel_lights(*scene, *view, env.fog_density > 0.0f, s.per_pixel == volumetric_pixel_e::ALL,
                         !s.dense_per_pixel, w.lights.count, g_frame.pixel_lights);
        }
        if (!g_frame.pixel_lights.empty())
        {
            g_frame.flags |= s.per_pixel == volumetric_pixel_e::ALL ? TAU_FROXEL_SKIP_LOCAL : TAU_FROXEL_SKIP_OPTED;
        }
        g_stats.pixel_lights = static_cast<u32_t>(g_frame.pixel_lights.size());
        // last frame's source only where its history holds (not after a cut or a load)
        d.flags |= TAU_FOG_GRID | (consecutive && g_state.source && g_frame.hist_valid ? TAU_FOG_SOURCE_PREV : 0u);
        d.dims = {x, y, z};
        d.near = TAU_FROXEL_NEAR;
        d.far = std::max(env.fog_distance * s.distance_scale, 2.0f * TAU_FROXEL_NEAR);

        g_state.history_frames = g_frame.hist_in.valid() ? g_state.history_frames + 1 : 0;
        g_state.view_hash = view->name_hash;
        g_state.dims[0] = x;
        g_state.dims[1] = y;
        g_state.dims[2] = z;
        g_state.frame = now;
        g_state.source = false;

        const u64_t voxels = u64_t(x) * y * z;
        const u64_t gi_voxels = u64_t(gi_dim(x)) * gi_dim(y) * gi_dim(z);
        g_stats.grid = true;
        g_stats.dims[0] = x;
        g_stats.dims[1] = y;
        g_stats.dims[2] = z;
        g_stats.history_frames = g_state.history_frames;
        g_stats.bytes = (2 * voxels + gi_voxels) * 8;
        g_stats.far = d.far;
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        using graph::access_e;
        if (!t.fog.grid) { return; }
        ZoneScoped;
        const u32_t* dims = &g_frame.data.dims.x;
        t.fog.integrated = graph::create_image(g, "FroxelIntegrated", grid_desc(dims[0], dims[1], dims[2]));
        for (u32_t c = 0; c < 3; c++)
        {
            static constexpr const char* NAMES[3] = {"FroxelGiR", "FroxelGiG", "FroxelGiB"};
            t.fog.gi_sh[c] =
                graph::create_image(g, NAMES[c], grid_desc(gi_dim(dims[0]), gi_dim(dims[1]), gi_dim(dims[2])));
        }

        pass_t d;
        d.lights = w.lights;
        std::copy_n(dims, 3, d.dims);
        d.view_hash = g_frame.view_hash;
        d.hist_in = g_frame.hist_in;
        d.lit = t.fog.lit;
        d.integrated = t.fog.integrated;
        std::copy_n(t.fog.gi_sh, 3, d.gi_sh);
        d.source = t.fog.source;
        d.blend = g_frame.hist_in.valid() ? g_frame.blend : 1.0f;
        d.flags = g_frame.flags;
        d.near_taps = w.settings->graphics.volumetrics.near_taps;
        d.medium = g_frame.lights_in_medium && w.lights.count > 0;
        d.dense = !g_frame.dense.empty();

        // the medium's light: the GI's probes and the sky, the lights and their shadows
        const auto lighting = [&](graph::pass_h pass)
        {
            frame::use_tables(g, pass, w);
            gi::use(g, pass, w);
            sky::use(g, pass, w.sky);
            light_grid::use(g, pass, w.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            use_media(g, pass);
        };
        graph::pass_h pass = graph::add_pass(g, "FroxelGI", &record_gi, d);
        lighting(pass);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, access_e::STORAGE_WRITE); }
        graph::use(g, pass, t.fog.source, access_e::STORAGE_WRITE);

        pass = graph::add_pass(g, "FroxelLight", &record_light, d);
        lighting(pass);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, access_e::SAMPLED); }
        if (g_frame.hist_in.valid()) { graph::use(g, pass, g_frame.hist_in, access_e::SAMPLED); }
        graph::use(g, pass, t.fog.lit, access_e::STORAGE_WRITE);

        pass = graph::add_pass(g, "FroxelIntegrate", &record_integrate, d);
        graph::use(g, pass, t.fog.lit, access_e::STORAGE_READ);
        graph::use(g, pass, t.fog.integrated, access_e::STORAGE_WRITE);
        g_state.source = true;
        g_frame.source = t.fog.source;
    }

    void commit(const graph::graph_t& g)
    {
        for (const dense_job_t& job : g_frame.dense_jobs)
        {
            if (!graph::failed(g, job.out)) { continue; }
            // baked again next frame, its grids with it
            dense_slot_t& st = g_dense[job.slot];
            if (job.kind != dense_job_e::GRID) { st.hash = 0; }
            else if (job.grid == ~0u) { st.dir_built = false; }
            else
            {
                st.lights[job.grid].built = false;
            }
        }
        g_frame.dense_jobs.clear();
        if (g_frame.source.valid() && graph::failed(g, g_frame.source)) { g_state.source = false; }
        g_frame.source = {};
    }

    bool lights_in_medium() { return g_frame.lights_in_medium; }

    bool dense_media() { return !g_frame.dense.empty(); }

    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        if (!g_frame.medium || !t.settings->graphics.volumetrics.enabled) { return; }
        gpu::FogData& base = g_frame.data;
        if (!g_frame.lists)
        {
            g_frame.lists = true;
            if (!g_frame.volumes.empty())
            {
                base.volumes =
                    upload_frame_buffer(g_frame.volumes.data(), g_frame.volumes.size() * sizeof(gpu::FogVolume))
                        .address;
            }
            if (!g_frame.light_media.empty())
            {
                base.light_media =
                    upload_frame_buffer(g_frame.light_media.data(), g_frame.light_media.size() * sizeof(u32_t)).address;
            }
            if (!g_frame.dense.empty())
            {
                // the textures' ids as compiled
                for (u32_t i = 0; i < g_frame.dense.size(); i++)
                {
                    gpu::FogDenseVolume& v = g_frame.dense[i];
                    const dense_images_t& im = g_frame.dense_images[i];
                    v.density_tex = graph::sampled_id(g, im.density);
                    v.bricks = graph::sampled_id(g, im.bricks);
                    v.dir_light_t = im.dir_t.valid() ? graph::sampled_id(g, im.dir_t) : 0u;
                    for (u32_t k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                    {
                        v.light_t[k] = im.light_t[k].valid() ? graph::sampled_id(g, im.light_t[k]) : 0u;
                    }
                }
                base.dense =
                    upload_frame_buffer(g_frame.dense.data(), g_frame.dense.size() * sizeof(gpu::FogDenseVolume))
                        .address;
                if (!g_frame.light_dense.empty())
                {
                    base.light_dense =
                        upload_frame_buffer(g_frame.light_dense.data(), g_frame.light_dense.size() * sizeof(u32_t))
                            .address;
                }
            }
        }

        // the grid's view: its froxels, per-pixel lights and march; the others: the medium only
        const bool grid = t.fog.grid && t.fog.integrated.valid();
        VkDeviceAddress& address = grid ? g_frame.address : g_frame.medium_address;
        if (address == 0)
        {
            gpu::FogData d = base;
            if (!grid)
            {
                d.flags &= ~(TAU_FOG_GRID | TAU_FOG_SOURCE_PREV);
                if (!g_frame.dense.empty()) { d.flags |= TAU_FOG_DENSE_GRID; }
            }
            else
            {
                // the march takes the dense volumes, else the grid
                if (!g_frame.dense.empty())
                {
                    if (graph::realized(g, t.fog.dense_scatter))
                    {
                        d.flags |= TAU_FOG_DENSE_MARCH;
                        d.dense_scatter = graph::sampled_id(g, t.fog.dense_scatter);
                        d.dense_depth = graph::sampled_id(g, t.fog.dense_depth);
                        d.dense_scale = g_state.dense_scale;
                    }
                    else
                    {
                        d.flags |= TAU_FOG_DENSE_GRID;
                    }
                }
                // a view that reads no grid culls its passes, the source can stay for the GI's rays: 0, none
                const auto id = [&g](graph::image_h h) { return graph::realized(g, h) ? graph::sampled_id(g, h) : 0u; };
                d.integrated = id(t.fog.integrated);
                d.source = id(t.fog.source);
                for (u32_t c = 0; c < 3; c++) { d.gi_sh[c] = id(t.fog.gi_sh[c]); }
                if (graph::realized(g, t.fog.lights))
                {
                    d.flags |= TAU_FOG_PIXEL_LIGHTS;
                    d.lights_inscatter = graph::sampled_id(g, t.fog.lights);
                    d.lights_depth = graph::sampled_id(g, t.fog.lights_depth);
                    d.lights_scale = g_state.pixel_scale;
                }
            }
            address = upload_frame_buffer(&d, sizeof(d)).address;
        }
        globals.fog = address;
    }

    void use_media(graph::graph_t& g, graph::pass_h pass)
    {
        for (const dense_images_t& im : g_frame.dense_images)
        {
            graph::use(g, pass, im.density, graph::access_e::SAMPLED);
            graph::use(g, pass, im.bricks, graph::access_e::SAMPLED);
            if (im.dir_t.valid()) { graph::use(g, pass, im.dir_t, graph::access_e::SAMPLED); }
            for (const graph::image_h h : im.light_t)
            {
                if (h.valid()) { graph::use(g, pass, h, graph::access_e::SAMPLED); }
            }
        }
    }

    u64_t media_version() { return g_media_version; }

    namespace
    {
        // the per-pixel lights and the dense march, once built (fog_pixel_lights, fog_dense_at)
        void use_per_pixel(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
        {
            if (t.fog.lights.valid())
            {
                graph::use(g, pass, t.fog.lights, graph::access_e::SAMPLED);
                graph::use(g, pass, t.fog.lights_depth, graph::access_e::SAMPLED);
            }
            if (t.fog.dense_scatter.valid())
            {
                graph::use(g, pass, t.fog.dense_scatter, graph::access_e::SAMPLED);
                graph::use(g, pass, t.fog.dense_depth, graph::access_e::SAMPLED);
            }
        }
    } // namespace

    void use_grid(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_media(g, pass);
        if (t.fog.grid && t.fog.integrated.valid()) { graph::use(g, pass, t.fog.integrated, graph::access_e::SAMPLED); }
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_grid(g, pass, t);
        if (!t.fog.grid || !t.fog.integrated.valid()) { return; }
        graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, graph::access_e::SAMPLED); }
        use_per_pixel(g, pass, t);
    }

    void use_source(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_media(g, pass);
        if (t.fog.source.valid()) { graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED); }
    }

    namespace
    {
        bool is_view(frame::debug_view_e view)
        { return view == frame::debug_view_e::FOG_INSCATTER || view == frame::debug_view_e::FOG_TRANSMITTANCE; }
    } // namespace

    namespace
    {
        struct march_t
        {
            frame::world_targets_t::lights_t lights;
            graph::image_h depth;
            graph::image_h hist_in;
            graph::image_h hist_depth_in;
            graph::image_h out;
            graph::image_h depth_out;
            u32_t scale = 2;
            u32_t steps = 64;
            f32 blend = 1.0f;
            u32_t size[2] = {};
            u32_t flags = 0;
            u32_t view_hash = 0;
        };

        void record_march(const graph::record_ctx_t& rc, const void* data)
        {
            const march_t& d = *static_cast<const march_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::FogDenseParams p = {};
            if (d.lights.count > 0) { p.lights = light_grid::refs(g, d.lights); }
            p.depth = graph::sampled_id(g, d.depth);
            p.hist_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_in) : 0u;
            p.hist_depth_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_depth_in) : 0u;
            p.out = graph::storage_id(g, d.out);
            p.depth_out = graph::storage_id(g, d.depth_out);
            p.scale = d.scale;
            p.steps = d.steps;
            p.blend = d.blend;
            p.size = {d.size[0], d.size[1]};
            p.flags = d.flags;
            if (!pipelines::bind(rc, g_march, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.size[0] + TAU_FOG_DENSE_GROUP - 1) / TAU_FOG_DENSE_GROUP,
                          (d.size[1] + TAU_FOG_DENSE_GROUP - 1) / TAU_FOG_DENSE_GROUP, 1);
        }

        // the dense volumes' march into t.fog.dense_scatter / dense_depth
        void march(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, u32_t view_hash)
        {
            using graph::access_e;
            const volumetric_settings_t& s = t.settings->graphics.volumetrics;
            march_t d;
            d.scale = s.dense_scale;
            d.steps = s.dense_steps;
            // every light: the per-pixel lights and the grid leave the dense volumes to it
            d.flags = g_frame.flags & ~(TAU_FROXEL_SKIP_OPTED | TAU_FROXEL_SKIP_LOCAL);
            const VkExtent2D de = graph::extent(g, t.scene_depth);
            d.size[0] = (de.width + d.scale - 1) / d.scale;
            d.size[1] = (de.height + d.scale - 1) / d.scale;
            const graph::image_desc_t desc = {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                              .width = d.size[0],
                                              .height = d.size[1],
                                              .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
            // (in-scatter less what it hides, transmittance), (the block's depth, the extinction's mean and spread)
            const history::pair_t hist = history::persistent_pair(g, t.history, DENSE_HISTORY, desc);
            const history::pair_t hist_depth = history::persistent_pair(g, t.history, DENSE_DEPTH, desc);
            d.out = hist.current;
            d.depth_out = hist_depth.current;
            if (hist.valid && hist_depth.valid && s.history > 0.0f)
            {
                d.hist_in = hist.previous;
                d.hist_depth_in = hist_depth.previous;
                d.blend = std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f);
            }
            d.lights = w.lights;
            d.depth = t.scene_depth;
            d.view_hash = view_hash;
            const graph::pass_h pass = graph::add_pass(g, "FogDense", &record_march, d);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            use(g, pass, t);
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            if (d.hist_in.valid())
            {
                graph::use(g, pass, d.hist_in, access_e::SAMPLED);
                graph::use(g, pass, d.hist_depth_in, access_e::SAMPLED);
            }
            graph::use(g, pass, d.out, access_e::STORAGE_WRITE);
            graph::use(g, pass, d.depth_out, access_e::STORAGE_WRITE);
            t.fog.dense_scatter = d.out;
            t.fog.dense_depth = d.depth_out;
            g_state.dense_scale = d.scale;
            g_stats.march_bytes = 2ull * d.size[0] * d.size[1] * (8 + 8);
        }

        // the per-pixel lights into t.fog.lights / lights_depth
        void pixel(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, u32_t view_hash)
        {
            using graph::access_e;
            const volumetric_settings_t& s = t.settings->graphics.volumetrics;
            lights_t d;
            d.scale = s.per_pixel_scale;
            d.samples = s.per_pixel_samples;
            const VkExtent2D de = graph::extent(g, t.scene_depth);
            d.size[0] = (de.width + d.scale - 1) / d.scale;
            d.size[1] = (de.height + d.scale - 1) / d.scale;
            const auto desc = [&](VkFormat format) -> graph::image_desc_t
            {
                return {.format = format,
                        .width = d.size[0],
                        .height = d.size[1],
                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
            };
            // the in-scatter, its mean depth and spread
            const history::pair_t hist =
                history::persistent_pair(g, t.history, LIGHTS_HISTORY, desc(VK_FORMAT_R16G16B16A16_SFLOAT));
            const history::pair_t hist_depth =
                history::persistent_pair(g, t.history, LIGHTS_DEPTH, desc(VK_FORMAT_R16G16_SFLOAT));
            d.out = hist.current;
            d.depth_out = hist_depth.current;
            if (hist.valid && hist_depth.valid && s.history > 0.0f)
            {
                d.hist_in = hist.previous;
                d.hist_depth_in = hist_depth.previous;
                d.blend = std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f);
            }
            d.lights = w.lights;
            d.depth = t.scene_depth;
            d.view_hash = view_hash;
            d.list =
                upload_frame_buffer(g_frame.pixel_lights.data(), g_frame.pixel_lights.size() * sizeof(u32_t)).address;
            d.count = static_cast<u32_t>(g_frame.pixel_lights.size());
            d.dense = !g_frame.dense.empty();
            const graph::pass_h pass = graph::add_pass(g, "FogLights", &record_lights, d);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            // the grid's transmittance; the dense part computed here from the medium, not read from the march
            use_grid(g, pass, t);
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            light_shadows::use(g, pass, w.local_shadows);
            if (d.hist_in.valid())
            {
                graph::use(g, pass, d.hist_in, access_e::SAMPLED);
                graph::use(g, pass, d.hist_depth_in, access_e::SAMPLED);
            }
            graph::use(g, pass, d.out, access_e::STORAGE_WRITE);
            graph::use(g, pass, d.depth_out, access_e::STORAGE_WRITE);
            t.fog.lights = d.out;
            t.fog.lights_depth = d.depth_out;
            g_state.pixel_scale = d.scale;
            g_stats.pixel_bytes = 2ull * d.size[0] * d.size[1] * (8 + 4);
        }
    } // namespace

    bool apply(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const u32_t view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        using graph::access_e;
        if (!t.fog.grid || !t.fog.integrated.valid() || !t.scene_color.valid() || view_hash != g_frame.view_hash)
        {
            return false;
        }
        ZoneScoped;
        if (t.settings->graphics.volumetrics.dense_per_pixel && g_frame.dense_in_view && t.scene_depth.valid())
        {
            march(g, w, t, view_hash);
        }
        if (!g_frame.pixel_lights.empty() && t.scene_depth.valid()) { pixel(g, w, t, view_hash); }
        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const graph::image_h out =
            graph::create_image(g, "FogApplied",
                                {.format = graph::format(g, t.scene_color),
                                 .width = extent.width,
                                 .height = extent.height,
                                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
        apply_t d;
        d.in = t.scene_color;
        d.out = out;
        d.depth = t.scene_depth;
        d.view = is_view(view) ? static_cast<u32_t>(view) : 0u;
        d.extent = extent;
        d.view_hash = view_hash;
        const graph::pass_h pass = graph::add_pass(g, "FogApply", &record_apply, d);
        graph::use(g, pass, t.scene_color, access_e::STORAGE_READ);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        sky::use(g, pass, w.sky);
        use_grid(g, pass, t);
        use_per_pixel(g, pass, t);
        graph::use(g, pass, out, access_e::STORAGE_WRITE);
        t.scene_color = out;
        return true;
    }

    stats_t stats() { return g_stats; }

    void write_stats(u32_t, stats::sink_t& out)
    {
        const stats_t& s = g_stats;
        if (!s.medium) { return; }
        constexpr f64 MB = 1024.0 * 1024.0;
        out.line(
            "fog: {} volumes, grid {}x{}x{} to {:.1f} m, history {} frames, {:.1f} MB, {} lights reach a volume{}, {} "
            "lights per pixel ({:.1f} MB)",
            s.volumes, s.dims[0], s.dims[1], s.dims[2], s.far, s.history_frames, static_cast<f64>(s.bytes) / MB,
            s.lights_in_volumes, s.lights_in_medium ? " (the lights through the medium)" : "", s.pixel_lights,
            static_cast<f64>(s.pixel_bytes) / MB);
        if (s.dense > 0)
        {
            out.line("dense fog: {} volumes, {:.1f} MB, last frame {} baked / {} grids, march {:.1f} MB", s.dense,
                     static_cast<f64>(s.dense_bytes) / MB, s.dense_baked, s.dense_grids,
                     static_cast<f64>(s.march_bytes) / MB);
        }
    }
} // namespace tau::renderer::volumetrics
