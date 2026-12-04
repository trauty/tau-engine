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
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::renderer::volumetrics
{
    namespace
    {
        constexpr const char* FROXELS = "engine://assets/shaders/froxels.slang";
        constexpr const char* APPLY = "engine://assets/shaders/fog_apply.slang";
        constexpr const char* LIGHTS = "engine://assets/shaders/fog_lights.slang";
        constexpr const char* HISTORY = "Froxels";
        constexpr const char* LIGHTS_HISTORY = "FogLights";
        constexpr const char* LIGHTS_DEPTH = "FogLightsDepth";
        constexpr const char* SOURCE = "FroxelSource";
        constexpr VkFormat FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
        // the history's blend per frame at least: 50 frames
        constexpr f32 MIN_BLEND = 0.02f;

        // by the medium (the local lights through it); the light pass also by the near-light taps (1)
        pipelines::pipeline_h g_gi[2];
        pipelines::pipeline_h g_light[4];
        pipelines::pipeline_h g_integrate;
        pipelines::pipeline_h g_lights;
        pipelines::pipeline_h g_apply;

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
            bool lights_in_medium = false;
            u32_t view_hash = 0;
            VkExtent2D extent{};
            // the history's: valid (last frame's at the same dims), its blend
            bool hist_valid = false;
            f32 blend = 1.0f;
            u32_t flags = 0;
            graph::image_h hist_in;
            // the uploaded FogData, 0 until fill_globals
            VkDeviceAddress address = 0;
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
            // the per-pixel lights' history pair (the same view): its texels, the frame that wrote it, 0: none
            u32_t pixel_size[2] = {};
            u64_t pixel_frame = 0;
            u32_t pixel_scale = 2;
            bool pixel = false;
        };
        state_t g_state;
        stats_t g_stats;

        u32_t view_key(u32_t view_hash, const char* name)
        { return ((hash_string(name) ^ view_hash * 0x9E3779B1u) & ~3u) | 1u; }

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

        // each light slot's volumes: those whose bounds its range sphere reaches (every point it lights lies inside
        // it, so the segment towards it crosses no other). Returns the lights among them the view can see lit: their
        // sphere touches its frustum
        u32_t light_media(const render_scene_t& scene, const frame::render_view_t* view, std::vector<u32_t>& out)
        {
            u32_t in_view = 0;
            table::table_t& lights = const_cast<table::table_t&>(scene.lights);
            out.assign(std::max(lights.slots, 1u), 0u);
            for (u32_t slot = 0; slot < lights.slots; slot++)
            {
                const gpu::Light& l = *static_cast<const gpu::Light*>(table::row(lights, 0, slot));
                if (!(l.range > 0.0f)) { continue; }
                for (u32_t i = 0; i < scene.fog_volumes.size(); i++)
                {
                    const gpu::FogVolume& v = scene.fog_volumes[i];
                    f32 d2 = 0.0f;
                    for (u32_t a = 0; a < 3; a++)
                    {
                        const f32 p = (&l.position.x)[a];
                        const f32 d = p - std::clamp(p, (&v.aabb_lo.x)[a], (&v.aabb_hi.x)[a]);
                        d2 += d * d;
                    }
                    if (d2 <= l.range * l.range) { out[slot] |= 1u << std::min(i, 31u); }
                }
                if (out[slot] != 0 && seen(view, l.position, l.range)) { in_view++; }
            }
            return in_view;
        }

        // the lights scattering per pixel (opted in, or all): scattering at all, their range touching the view's
        // frustum and reaching into the medium (the height fog: everywhere, else a volume: light_media)
        void pixel_lights(const render_scene_t& scene, const frame::render_view_t& view, bool height, bool all,
                          std::vector<u32_t>& out)
        {
            out.clear();
            table::table_t& lights = const_cast<table::table_t&>(scene.lights);
            for (u32_t slot = 0; slot < lights.slots; slot++)
            {
                const gpu::Light& l = *static_cast<const gpu::Light*>(table::row(lights, 0, slot));
                const gpu::LightShape& shape = *static_cast<const gpu::LightShape*>(table::row(lights, 1, slot));
                if (!(l.range > 0.0f) || !(shape.volumetric > 0.0f)) { continue; }
                if (!all && (l.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) == 0) { continue; }
                if (!height && (slot >= g_frame.light_media.size() || g_frame.light_media[slot] == 0)) { continue; }
                if (!seen(&view, l.position, l.range)) { continue; }
                out.push_back(slot);
            }
        }

        // the columns' cell count at 16:9 (160: 160 x 90) at any aspect, split by it; at most a cell per 4 px
        void grid_xy(u32_t columns, VkExtent2D extent, u32_t& x, u32_t& y)
        {
            const f64 c = static_cast<f64>(std::clamp(columns, 16u, 512u));
            const f64 cells = c * std::round(c * 9.0 / 16.0);
            const f64 aspect = static_cast<f64>(extent.width) / static_cast<f64>(extent.height);
            const auto axis = [](f64 v, u32_t pixels)
            { return std::clamp(static_cast<u32_t>(std::lround(v)), 1u, std::min(512u, (pixels + 3) / 4)); };
            x = axis(std::sqrt(cells * aspect), extent.width);
            y = axis(std::sqrt(cells / aspect), extent.height);
        }

        void release_pixel(graph::graph_t& g)
        {
            if (!g_state.pixel) { return; }
            history::release_pair(g, g_state.view_hash, LIGHTS_HISTORY);
            history::release_pair(g, g_state.view_hash, LIGHTS_DEPTH);
            g_state.pixel = false;
            g_state.pixel_size[0] = g_state.pixel_size[1] = 0;
        }

        void release(graph::graph_t& g)
        {
            if (g_state.view_hash == 0) { return; }
            release_pixel(g);
            history::release_pair(g, g_state.view_hash, HISTORY);
            const u32_t key = view_key(g_state.view_hash, SOURCE);
            if (graph::persistent_alive(g, SOURCE, key)) { graph::release_persistent(g, SOURCE, key); }
            g_state = {};
        }

        struct pass_t
        {
            frame::targets_t::lights_t lights;
            graph::image_h hist_in;
            graph::image_h lit;
            graph::image_h integrated;
            graph::image_h gi_sh[3];
            graph::image_h source;
            f32 blend = 1.0f;
            u32_t flags = 0;
            u32_t near_taps = 1;
            bool medium = false;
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
            p.integrated = graph::storage_id(g, d.integrated);
            for (u32_t c = 0; c < 3; c++) { p.sh_out[c] = graph::storage_id(g, d.gi_sh[c]); }
            p.source_out = graph::storage_id(g, d.source);
            p.blend = d.blend;
            p.flags = d.flags;
            p.near_taps = d.near_taps;
            if (!pipelines::bind(rc.cmd, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (x + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP,
                          (y + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP, z);
        }

        void record_gi(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_gi[d.medium ? 1 : 0], d, gi_dim(d.dims[0]), gi_dim(d.dims[1]), gi_dim(d.dims[2]));
        }

        void record_light(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_light[(d.near_taps > 1 ? 1 : 0) | (d.medium ? 2 : 0)], d, d.dims[0], d.dims[1], d.dims[2]);
        }

        void record_integrate(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_integrate, d, d.dims[0], d.dims[1], 1);
        }

        struct lights_t
        {
            frame::targets_t::lights_t lights;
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
        };

        void record_lights(const graph::record_ctx_t& rc, const void* data)
        {
            const lights_t& d = *static_cast<const lights_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::LightRefs refs = light_grid::refs(g, d.lights);
            gpu::FogLightsParams p = {};
            p.lights = refs.lights;
            p.shapes = refs.shapes;
            p.list =
                upload_frame_buffer(g_frame.pixel_lights.data(), g_frame.pixel_lights.size() * sizeof(u32_t)).address;
            p.count = static_cast<u32_t>(g_frame.pixel_lights.size());
            p.depth = graph::sampled_id(g, d.depth);
            p.hist_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_in) : 0u;
            p.hist_depth_in = d.hist_in.valid() ? graph::sampled_id(g, d.hist_depth_in) : 0u;
            p.out = graph::storage_id(g, d.out);
            p.depth_out = graph::storage_id(g, d.depth_out);
            p.scale = d.scale;
            p.samples = d.samples;
            p.blend = d.blend;
            p.size = {d.size[0], d.size[1]};
            if (!pipelines::bind(rc.cmd, g_lights, frame::view_globals_offset(d.view_hash))) { return; }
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
            if (!pipelines::bind(rc.cmd, g_apply, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.extent.width + 7) / 8, (d.extent.height + 7) / 8, 1);
        }
    } // namespace

    void init()
    {
        g_gi[0] = pipelines::find(FROXELS, "cs_froxel_gi");
        g_gi[1] = pipelines::find(FROXELS, "cs_froxel_gi_medium");
        g_light[0] = pipelines::find(FROXELS, "cs_froxel_light");
        g_light[1] = pipelines::find(FROXELS, "cs_froxel_light_near");
        g_light[2] = pipelines::find(FROXELS, "cs_froxel_light_medium");
        g_light[3] = pipelines::find(FROXELS, "cs_froxel_light_near_medium");
        g_integrate = pipelines::find(FROXELS, "cs_froxel_integrate");
        g_lights = pipelines::find(LIGHTS, "cs_fog_lights");
        g_apply = pipelines::find(APPLY, "cs_fog_apply");
    }

    void shutdown()
    {
        for (pipelines::pipeline_h& h : g_gi) { h = {}; }
        for (pipelines::pipeline_h& h : g_light) { h = {}; }
        g_integrate = {};
        g_lights = {};
        g_apply = {};
        g_frame = {};
        g_state = {};
        g_stats = {};
    }

    void begin(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const frame::render_view_t* view)
    {
        t.fog = {};
        g_frame = {};
        g_stats = {};
        const volumetric_settings_t& s = settings::get().volumetrics;
        if (!scene || !s.enabled || (scene->environment.fog_density <= 0.0f && scene->fog_volumes.empty()))
        {
            release(g);
            return;
        }
        ZoneScoped;
        const scene_environment_t& env = scene->environment;
        g_frame.medium = true;
        g_frame.volumes = scene->fog_volumes;
        // the medium kernels where some light the view sees lit reaches into it (the height fog: everywhere); the
        // per-pixel lights clip their rays to the volumes they reach
        u32_t in_view = 0;
        if ((s.light_transmittance || s.per_pixel != volumetric_pixel_e::OFF) && !g_frame.volumes.empty())
        {
            in_view = light_media(*scene, view && view->extent.width > 0 ? view : nullptr, g_frame.light_media);
        }
        g_stats.lights_in_volumes = static_cast<u32_t>(
            std::count_if(g_frame.light_media.begin(), g_frame.light_media.end(), [](u32_t m) { return m != 0; }));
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
        d.flags = (s.gi_rays ? TAU_FOG_RAYS : 0u) | (s.beyond ? TAU_FOG_BEYOND : 0u) |
                  (s.smooth ? TAU_FOG_SMOOTH : 0u) | (s.light_transmittance ? TAU_FOG_LIGHT_T : 0u);
        g_stats.medium = true;
        g_stats.volumes = d.volume_count;
        if (!view || view->extent.width == 0 || view->extent.height == 0)
        {
            release(g);
            return;
        }

        u32_t x = 0;
        u32_t y = 0;
        grid_xy(s.columns, view->extent, x, y);
        const u32_t z = std::clamp(s.slices, 8u, 256u);
        if (g_state.view_hash != 0 && g_state.view_hash != view->name_hash) { release(g); }
        const bool same = g_state.view_hash == view->name_hash && g_state.dims[0] == x && g_state.dims[1] == y &&
                          g_state.dims[2] == z;
        const u64_t now = frame::frame_number();
        const bool consecutive = same && g_state.frame + 1 == now;

        const history::history_t hh = {t.prev.valid, t.prev.cut, t.prev.parity};
        const history::pair_t hist =
            history::persistent_pair(g, view->name_hash, HISTORY, "PrevFroxels", grid_desc(x, y, z), hh);
        t.fog.lit = hist.current;
        t.fog.source = graph::persistent_image(g, SOURCE, grid_desc(gi_dim(x), gi_dim(y), gi_dim(z)),
                                               view_key(view->name_hash, SOURCE));
        t.fog.grid = true;
        g_frame.grid = true;
        g_frame.view_hash = view->name_hash;
        g_frame.extent = view->extent;
        // a cut, a load, a resize: the history and last frame's source start over
        g_frame.hist_valid = consecutive && t.prev.valid;
        if (g_frame.hist_valid && s.history > 0.0f)
        {
            g_frame.hist_in = hist.previous;
            g_frame.blend = std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f);
        }
        g_frame.flags = (s.dir_light ? TAU_FROXEL_DIR_LIGHT : 0u) | (s.local_lights ? TAU_FROXEL_LOCAL : 0u) |
                        (s.gi ? TAU_FROXEL_GI : 0u);
        // the lights scattering per pixel leave the froxels' light pass (their GI source keeps them)
        if (s.per_pixel != volumetric_pixel_e::OFF && s.local_lights)
        {
            pixel_lights(*scene, *view, env.fog_density > 0.0f, s.per_pixel == volumetric_pixel_e::ALL,
                         g_frame.pixel_lights);
        }
        if (g_frame.pixel_lights.empty()) { release_pixel(g); }
        else
        {
            g_frame.flags |= s.per_pixel == volumetric_pixel_e::ALL ? TAU_FROXEL_SKIP_LOCAL : TAU_FROXEL_SKIP_OPTED;
        }
        g_stats.pixel_lights = static_cast<u32_t>(g_frame.pixel_lights.size());
        d.flags |= TAU_FOG_GRID | (consecutive && g_state.source ? TAU_FOG_SOURCE_PREV : 0u);
        d.dims = {x, y, z};
        d.near = TAU_FROXEL_NEAR;
        d.far = std::max(env.fog_distance * std::max(s.distance_scale, 0.01f), 2.0f * TAU_FROXEL_NEAR);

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

    void build(graph::graph_t& g, frame::targets_t& t)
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
        d.lights = t.lights;
        std::copy_n(dims, 3, d.dims);
        d.view_hash = g_frame.view_hash;
        d.hist_in = g_frame.hist_in;
        d.lit = t.fog.lit;
        d.integrated = t.fog.integrated;
        std::copy_n(t.fog.gi_sh, 3, d.gi_sh);
        d.source = t.fog.source;
        d.blend = g_frame.hist_in.valid() ? g_frame.blend : 1.0f;
        d.flags = g_frame.flags;
        d.near_taps = std::clamp(settings::get().volumetrics.near_taps, 1u, 32u);
        d.medium = g_frame.lights_in_medium && t.lights.count > 0;

        // the medium's light: the GI's probes and the sky, the lights and their shadows
        const auto lighting = [&](graph::pass_h pass)
        {
            gi::use(g, pass, t);
            sky::use(g, pass, t.sky);
            light_grid::use(g, pass, t.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, t.local_shadows);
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
    }

    bool lights_in_medium() { return g_frame.lights_in_medium; }

    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals)
    {
        if (!g_frame.medium) { return; }
        if (g_frame.address == 0)
        {
            gpu::FogData d = g_frame.data;
            if (!g_frame.volumes.empty())
            {
                d.volumes = upload_frame_buffer(g_frame.volumes.data(), g_frame.volumes.size() * sizeof(gpu::FogVolume))
                                .address;
            }
            if (!g_frame.light_media.empty())
            {
                d.light_media =
                    upload_frame_buffer(g_frame.light_media.data(), g_frame.light_media.size() * sizeof(u32_t)).address;
            }
            if (t.fog.grid && t.fog.integrated.valid())
            {
                d.integrated = graph::sampled_id(g, t.fog.integrated);
                d.source = graph::sampled_id(g, t.fog.source);
                for (u32_t c = 0; c < 3; c++) { d.gi_sh[c] = graph::sampled_id(g, t.fog.gi_sh[c]); }
                if (t.fog.lights.valid())
                {
                    d.flags |= TAU_FOG_PIXEL_LIGHTS;
                    d.lights_inscatter = graph::sampled_id(g, t.fog.lights);
                    d.lights_depth = graph::sampled_id(g, t.fog.lights_depth);
                    d.lights_scale = g_state.pixel_scale;
                }
            }
            else
            {
                d.flags &= ~(TAU_FOG_GRID | TAU_FOG_SOURCE_PREV);
            }
            g_frame.address = upload_frame_buffer(&d, sizeof(d)).address;
        }
        globals.fog = g_frame.address;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
    {
        if (!t.fog.grid || !t.fog.integrated.valid()) { return; }
        graph::use(g, pass, t.fog.integrated, graph::access_e::SAMPLED);
        graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, graph::access_e::SAMPLED); }
        if (t.fog.lights.valid())
        {
            graph::use(g, pass, t.fog.lights, graph::access_e::SAMPLED);
            graph::use(g, pass, t.fog.lights_depth, graph::access_e::SAMPLED);
        }
    }

    void use_source(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
    {
        if (t.fog.source.valid()) { graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED); }
    }

    bool is_view(frame::debug_view_e view)
    { return view == frame::debug_view_e::FOG_INSCATTER || view == frame::debug_view_e::FOG_TRANSMITTANCE; }

    bool is_raw_view(frame::debug_view_e view) { return view == frame::debug_view_e::FOG_TRANSMITTANCE; }

    namespace
    {
        // the per-pixel lights into t.fog.lights / lights_depth
        void pixel(graph::graph_t& g, frame::targets_t& t, u32_t view_hash)
        {
            using graph::access_e;
            const volumetric_settings_t& s = settings::get().volumetrics;
            lights_t d;
            d.scale = std::clamp(s.per_pixel_scale, 1u, 4u);
            d.samples = std::clamp(s.per_pixel_samples, 1u, 64u);
            const VkExtent2D de = graph::extent(g, t.scene_depth);
            d.size[0] = (de.width + d.scale - 1) / d.scale;
            d.size[1] = (de.height + d.scale - 1) / d.scale;
            const u64_t now = frame::frame_number();
            const bool consecutive = g_state.pixel && g_state.pixel_size[0] == d.size[0] &&
                                     g_state.pixel_size[1] == d.size[1] && g_state.pixel_frame + 1 == now;
            const history::history_t hh = {t.prev.valid, t.prev.cut, t.prev.parity};
            const auto desc = [&](VkFormat format) -> graph::image_desc_t
            {
                return {.format = format,
                        .width = d.size[0],
                        .height = d.size[1],
                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
            };
            // the in-scatter, its mean depth and spread
            const history::pair_t hist = history::persistent_pair(g, view_hash, LIGHTS_HISTORY, "PrevFogLights",
                                                                  desc(VK_FORMAT_R16G16B16A16_SFLOAT), hh);
            const history::pair_t hist_depth = history::persistent_pair(
                g, view_hash, LIGHTS_DEPTH, "PrevFogLightsDepth", desc(VK_FORMAT_R16G16_SFLOAT), hh);
            d.out = hist.current;
            d.depth_out = hist_depth.current;
            if (consecutive && t.prev.valid && s.history > 0.0f)
            {
                d.hist_in = hist.previous;
                d.hist_depth_in = hist_depth.previous;
                d.blend = std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f);
            }
            d.lights = t.lights;
            d.depth = t.scene_depth;
            d.view_hash = view_hash;
            const graph::pass_h pass = graph::add_pass(g, "FogLights", &record_lights, d);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            use(g, pass, t);
            light_grid::use(g, pass, t.lights);
            light_shadows::use(g, pass, t.local_shadows);
            if (d.hist_in.valid())
            {
                graph::use(g, pass, d.hist_in, access_e::SAMPLED);
                graph::use(g, pass, d.hist_depth_in, access_e::SAMPLED);
            }
            graph::use(g, pass, d.out, access_e::STORAGE_WRITE);
            graph::use(g, pass, d.depth_out, access_e::STORAGE_WRITE);
            t.fog.lights = d.out;
            t.fog.lights_depth = d.depth_out;
            g_state.pixel = true;
            g_state.pixel_size[0] = d.size[0];
            g_state.pixel_size[1] = d.size[1];
            g_state.pixel_frame = now;
            g_state.pixel_scale = d.scale;
            g_stats.pixel_bytes = 2ull * d.size[0] * d.size[1] * (8 + 4);
        }
    } // namespace

    bool apply(graph::graph_t& g, frame::targets_t& t, u32_t view_hash, frame::debug_view_e view)
    {
        using graph::access_e;
        if (!t.fog.grid || !t.fog.integrated.valid() || !t.scene_color.valid() || view_hash != g_frame.view_hash)
        {
            return false;
        }
        ZoneScoped;
        if (!g_frame.pixel_lights.empty() && t.scene_depth.valid()) { pixel(g, t, view_hash); }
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
        sky::use(g, pass, t.sky);
        use(g, pass, t);
        graph::use(g, pass, out, access_e::STORAGE_WRITE);
        t.scene_color = out;
        return true;
    }

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::volumetrics
