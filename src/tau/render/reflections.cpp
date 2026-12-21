#include "reflections.h"

#include "tau/profiling.h"
#include "tau/render/decals.h"
#include "tau/render/gi_screen.h"
#include "tau/render/history.h"
#include "tau/render/hit_light.h"
#include "tau/render/hiz.h"
#include "tau/render/light_grid.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/regions.h"
#include "tau/render/settings.h"
#include "tau/render/visbuffer.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::reflections
{
    namespace
    {
        constexpr const char* PATH = "engine://assets/shaders/reflect.slang";
        constexpr const char* HISTORY = "Reflections";

        // per TAU_REFL_MODE_*
        // switch: the view's regions
        pipelines::family_h g_trace[3];
        pipelines::family_h g_resolve;
        pipelines::family_h g_temporal;
        pipelines::pipeline_h g_view;

        struct pass_t
        {
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h material;
            graph::image_h motion;
            // invalid: no screen lookup
            graph::image_h prev_color;
            graph::image_h prev_depth;
            graph::image_h prev_normal;
            // SSR: the closest-depth pyramid, invalid for rays
            graph::image_h hiz;
            u32 hiz_mips = 0;
            // SSR's fallback: the screen GI as the lighting reads it
            frame::view_targets_t::gi_screen_t ambient;
            bool has_ambient = false;
            visbuffer::drawn_lod_t lod;
            frame::world_targets_t::lights_t lights;
            decals::view_t decals;
            graph::image_h ray_a;
            graph::image_h ray_b;
            graph::image_h resolved;
            // invalid: no history
            graph::image_h hist_in;
            graph::image_h hist_out;
            // cs_reflect_view
            graph::image_h out;
            u32 scale = 0;
            u32 flags = 0;
            // TAU_REFL_MODE_*
            u32 mode = TAU_REFL_MODE_RAYS;
            f32 ssr_thickness = 0.0f;
            f32 rough_max = 0.0f;
            f32 n_max = 1.0f;
            u32 shadowed_lights = 0;
            u32 view = 0;
            u32 view_hash = 0;
            bool regions = false;
        };

        gpu::ReflectParams params(const graph::graph_t& g, const pass_t& d)
        {
            return {
                .clusters = visbuffer::drawn_lod_clusters(g, d.lod),
                .lights = light_grid::refs(g, d.lights),
                .decals = decals::refs(g, d.decals),
                .depth = graph::sampled_id(g, d.depth),
                .normal = graph::storage_id(g, d.normal),
                .material = graph::storage_id(g, d.material),
                .motion = graph::storage_id(g, d.motion),
                .vis = visbuffer::drawn_lod_vis(g, d.lod),
                .prev_color = graph::sampled_id(g, d.prev_color),
                .prev_depth = graph::sampled_id(g, d.prev_depth),
                .prev_normal = graph::storage_id(g, d.prev_normal),
                .ray_a = graph::storage_id(g, d.ray_a),
                .ray_b = graph::storage_id(g, d.ray_b),
                .resolved = graph::storage_id(g, d.resolved),
                .hist_in = graph::storage_id(g, d.hist_in),
                .hist_out = graph::storage_id(g, d.hist_out),
                .scale = d.scale,
                .flags = d.flags,
                .rough_max = d.rough_max,
                .n_max = d.n_max,
                .shadowed_lights = d.shadowed_lights,
                .view = d.view,
                .out = graph::storage_id(g, d.out),
                .hiz = graph::sampled_id(g, d.hiz),
                .hiz_mips = d.hiz_mips,
                .ssr_thickness = d.ssr_thickness,
                .ambient = d.has_ambient ? gi_screen::ambient_refs(g, d.ambient) : gpu::ScreenAmbientRefs{},
            };
        }

        void dispatch(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, VkExtent2D extent)
        {
            const gpu::ReflectParams p = params(*rc.graph, d);
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (extent.width + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP,
                          (extent.height + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP, 1);
        }

        void record_trace(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, pipelines::kernel(g_trace[d.mode], d.regions ? 1u : 0u), d, graph::extent(*rc.graph, d.ray_a));
        }

        void record_hiz(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            hiz::record(rc, d.depth, d.hiz, d.hiz_mips, graph::extent(*rc.graph, d.depth), true, d.view_hash);
        }

        void record_resolve(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, pipelines::kernel(g_resolve, d.regions ? 1u : 0u), d, graph::extent(*rc.graph, d.resolved));
        }

        void record_temporal(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, pipelines::kernel(g_temporal, d.regions ? 1u : 0u), d, graph::extent(*rc.graph, d.hist_out));
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_view, d, graph::extent(*rc.graph, d.out));
        }

        // the last build's passes, for the view
        pass_t g_last;
    } // namespace

    void init()
    {
        g_trace[TAU_REFL_MODE_RAYS] = pipelines::find_family(PATH, "cs_reflect_trace", {"regions"});
        g_trace[TAU_REFL_MODE_SSR] = pipelines::find_family(PATH, "cs_reflect_trace_ssr", {"regions"});
        g_trace[TAU_REFL_MODE_HYBRID] = pipelines::find_family(PATH, "cs_reflect_trace_hybrid", {"regions"});
        g_resolve = pipelines::find_family(PATH, "cs_reflect_resolve", {"regions"});
        g_temporal = pipelines::find_family(PATH, "cs_reflect_temporal", {"regions"});
        g_view = pipelines::find(PATH, "cs_reflect_view");
    }

    void shutdown()
    {
        for (pipelines::family_h& h : g_trace) { h = {}; }
        g_resolve = {};
        g_temporal = {};
        g_view = {};
        g_last = {};
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const frame::render_view_t& view = t.view;
        using graph::access_e;
        t.reflections = {};
        g_last = {};
        const reflection_settings_t& s = t.settings->graphics.reflections;
        const reflection_debug_t& debug = t.settings->debug.reflections;
        // off: the pair goes with this frame (history::end_frame)
        if (!(s.rough_max > 0.0f)) { return; }
        if (!t.gbuffer.normal.valid() || !t.vis.valid()) { return; }
        ZoneScoped;

        const u32 scale = s.scale;
        // AUTO: rays (the minimum spec traces in hardware)
        const u32 mode = s.trace == reflection_trace_e::SSR      ? TAU_REFL_MODE_SSR
                         : s.trace == reflection_trace_e::HYBRID ? TAU_REFL_MODE_HYBRID
                                                                 : TAU_REFL_MODE_RAYS;
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const auto storage = [](u32 width, u32 height) -> graph::image_desc_t
        {
            return {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                    .width = width,
                    .height = height,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT};
        };
        const history::pair_t hist =
            history::persistent_pair(g, t.history, HISTORY, storage(extent.width, extent.height));
        const bool valid = hist.valid;
        const bool temporal = s.history > 0.0f;

        const u32 rw = (extent.width + scale - 1) / scale;
        const u32 rh = (extent.height + scale - 1) / scale;
        pass_t d = {
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .material = t.gbuffer.material,
            .motion = t.gbuffer.motion,
            // a cut, a resize or the first frame: nothing to reuse
            .prev_color = t.prev.color,
            .prev_depth = valid && temporal ? t.prev.depth : graph::image_h{},
            .prev_normal = valid && temporal ? t.prev.normal : graph::image_h{},
            .lod = visbuffer::drawn_lod(t),
            .lights = w.lights,
            .decals = t.decals,
            .ray_a = graph::create_image(g, "ReflectRayA",
                                         {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = rw, .height = rh}),
            .ray_b = graph::create_image(g, "ReflectRayB",
                                         {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = rw, .height = rh}),
            .resolved = graph::create_image(
                g, "ReflectResolved",
                {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = extent.width, .height = extent.height}),
            .hist_in = valid && temporal ? hist.previous : graph::image_h{},
            .hist_out = hist.current,
            .scale = scale,
            .flags = (s.resolve ? TAU_REFL_RESOLVE : 0u) | (temporal ? TAU_REFL_TEMPORAL : 0u) |
                     (debug.cache ? 0u : TAU_REFL_NO_CACHE) | (debug.screen ? 0u : TAU_REFL_NO_SCREEN),
            .mode = mode,
            .ssr_thickness = s.ssr_thickness,
            .rough_max = s.rough_max,
            // the history's seconds as frames at this frame rate
            .n_max = std::clamp(s.history / frame::history_dt(), 1.0f, TAU_REFL_HISTORY_MAX),
            .shadowed_lights = t.settings->graphics.gi.cache_shadowed_lights,
            .view_hash = view.name_hash,
            .regions = regions::active(t),
        };

        graph::pass_h pass;
        if (mode != TAU_REFL_MODE_RAYS)
        {
            d.hiz_mips = hiz::mip_count(extent, TAU_REFL_HIZ_MIPS);
            const VkExtent2D hiz_image = hiz::image_extent(extent, d.hiz_mips);
            d.hiz = graph::create_image(g, "ReflectHiZ",
                                        {.format = VK_FORMAT_R32_SFLOAT,
                                         .width = hiz_image.width,
                                         .height = hiz_image.height,
                                         .mips = d.hiz_mips});
            d.ambient = t.gi_screen;
            d.has_ambient = mode == TAU_REFL_MODE_SSR;
            pass = graph::add_pass(g, "ReflectHiZ", &record_hiz, d);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            // every level written, each from the one above it (a barrier between the dispatches)
            graph::use(g, pass, d.hiz, access_e::STORAGE_WRITE);
        }

        pass = graph::add_pass(g, "ReflectTrace", &record_trace, d);
        regions::use(g, pass, t);
        frame::use_region_grids(g, pass, t);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.material, t.gbuffer.motion})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        if (d.prev_color.valid()) { graph::use(g, pass, d.prev_color, access_e::SAMPLED); }
        if (d.hiz.valid()) { graph::use(g, pass, d.hiz, access_e::SAMPLED); }
        // SSR's fallback: the lighting's ambient
        if (d.has_ambient)
        {
            gi_screen::use_lit(g, pass, t);
            reflection_probes::use(g, pass, w);
        }
        graph::use(g, pass, d.ray_a, access_e::STORAGE_WRITE);
        graph::use(g, pass, d.ray_b, access_e::STORAGE_WRITE);
        visbuffer::use_drawn_lod(g, pass, w, t);
        hit_light::use(g, pass, w, t);

        pass = graph::add_pass(g, "ReflectResolve", &record_resolve, d);
        regions::use(g, pass, t);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.material, d.ray_a, d.ray_b})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        graph::use(g, pass, d.resolved, access_e::STORAGE_WRITE);

        pass = graph::add_pass(g, "ReflectTemporal", &record_temporal, d);
        regions::use(g, pass, t);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.motion, d.ray_a, d.resolved})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        if (d.hist_in.valid())
        {
            graph::use(g, pass, d.prev_depth, access_e::SAMPLED);
            graph::use(g, pass, d.prev_normal, access_e::STORAGE_READ);
            graph::use(g, pass, d.hist_in, access_e::STORAGE_READ);
        }
        graph::use(g, pass, d.hist_out, access_e::STORAGE_WRITE);

        t.reflections = {.out = d.hist_out, .rough_max = s.rough_max, .fade = s.fade};
        g_last = d;
    }

    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        if (t.reflections.out.valid()) { graph::use(g, pass, t.reflections.out, graph::access_e::STORAGE_READ); }
    }

    void fill_globals(const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        if (!t.reflections.out.valid()) { return; }
        globals.refl_rough_max = t.reflections.rough_max;
        globals.refl_fade = t.reflections.fade;
    }

    namespace
    {
        bool is_view(frame::debug_view_e view)
        {
            using e = frame::debug_view_e;
            return view == e::REFLECTIONS || view == e::REFLECTION_SOURCE || view == e::REFLECTION_HISTORY;
        }
    } // namespace

    void view(graph::graph_t& g, frame::view_targets_t& t)
    {
        const u32 view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        using graph::access_e;
        if (!is_view(view) || !t.scene_color.valid()) { return; }
        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const graph::image_h color =
            graph::create_image(g, "ReflectView",
                                {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                 .width = extent.width,
                                 .height = extent.height,
                                 .clear = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
                                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
        t.scene_color = color;
        // no reflections this frame (off, nothing drawn): black
        if (!t.reflections.out.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "ReflectViewClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, color, access_e::COLOR_WRITE, graph::load_e::CLEAR);
            return;
        }
        pass_t d = g_last;
        d.out = color;
        d.view = static_cast<u32>(view);
        d.view_hash = view_hash;
        const graph::pass_h pass = graph::add_pass(g, "ReflectView", &record_view, d);
        for (const graph::image_h im : {d.ray_a, d.ray_b, d.hist_out})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        // the temporal's history test
        if (view == frame::debug_view_e::REFLECTION_HISTORY)
        {
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.motion, d.resolved})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
            if (d.hist_in.valid())
            {
                graph::use(g, pass, d.prev_depth, access_e::SAMPLED);
                graph::use(g, pass, d.prev_normal, access_e::STORAGE_READ);
                graph::use(g, pass, d.hist_in, access_e::STORAGE_READ);
            }
        }
        graph::use(g, pass, color, access_e::STORAGE_WRITE);
    }
} // namespace tau::renderer::reflections
