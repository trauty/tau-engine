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
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>

namespace tau::renderer::reflections
{
    namespace
    {
        constexpr const char* TRACE = "engine://assets/shaders/reflect_trace.slang";
        constexpr const char* GATHER = "engine://assets/shaders/reflect_gather.slang";
        constexpr const char* RESOLVE = "engine://assets/shaders/reflect_resolve.slang";
        constexpr const char* HISTORY = "Reflections";
        constexpr const char* GUIDES = "ReflectGuides";
        constexpr const char* TILES = "ReflectTiles";

        // seconds of history at least while the camera stands still and nothing changes in the reflection
        constexpr f32 HISTORY_STILL = 1.0f;

        // the lists' heads (groups x, y, z, count) in their buffer
        constexpr u32 LIST_RAYS = 0;
        constexpr u32 LIST_GATHER = 1;
        constexpr u32 LIST_TILES = 2;
        constexpr u32 LIST_DENSE = 3;
        constexpr u32 LISTS = 4;

        pipelines::pipeline_h g_lists;
        // per TAU_REFL_MODE_*; switches: the view's regions, the trace its fog and the world's plants
        pipelines::family_h g_trace[3];
        pipelines::pipeline_h g_gather;
        pipelines::family_h g_spread;
        pipelines::family_h g_resolve;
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
            // invalid: every hit reads the probes
            graph::image_h gather;
            graph::image_h gather_at;
            // where its rays found much light: last frame's (invalid: none) and this frame's
            graph::image_h guides_in;
            graph::image_h guides_out;
            // invalid: no history
            graph::image_h hist_in;
            graph::image_h hist_out;
            // cs_reflect_spread's rays, cs_reflect_view's picture
            graph::image_h out;
            // invalid: not known
            graph::image_h tiles_in;
            graph::image_h tiles_out;
            graph::buffer_h lists;
            // the words of the gather's listed groups in it
            u64 listed_at = 0;
            u64 listed_size = 0;
            u32 scale = 0;
            u32 flags = 0;
            // TAU_REFL_MODE_*
            u32 mode = TAU_REFL_MODE_RAYS;
            f32 ssr_thickness = 0.0f;
            f32 n_max = 1.0f;
            f32 n_still = 1.0f;
            f32 changing = 0.0f;
            u32 shadowed_lights = 0;
            u32 view = 0;
            u32 view_hash = 0;
            bool regions = false;
            // the world has plants
            bool sways = false;
            bool fog = false;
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
                .gather = graph::storage_id(g, d.gather),
                .gather_at = graph::storage_id(g, d.gather_at),
                .guides_in = graph::storage_id(g, d.guides_in),
                .guides_out = graph::storage_id(g, d.guides_out),
                .hist_in = graph::storage_id(g, d.hist_in),
                .hist_out = graph::storage_id(g, d.hist_out),
                .scale = d.scale,
                .flags = d.flags,
                .n_max = d.n_max,
                .n_still = d.n_still,
                .shadowed_lights = d.shadowed_lights,
                .view = d.view,
                .out = graph::storage_id(g, d.out),
                .hiz = graph::sampled_id(g, d.hiz),
                .hiz_mips = d.hiz_mips,
                .ssr_thickness = d.ssr_thickness,
                .tiles_in = graph::storage_id(g, d.tiles_in),
                .tiles_out = graph::storage_id(g, d.tiles_out),
                .changing = d.changing,
                .lists = graph::address(g, d.lists),
                .ambient = d.has_ambient ? gi_screen::ambient_refs(g, d.ambient) : gpu::ScreenAmbientRefs{},
            };
        }

        void push(const graph::record_ctx_t& rc, const pass_t& d, u32 list)
        {
            // the regions' rays through the virtual grid's source
            pipelines::push(rc.cmd, {0, d.regions ? volumetrics::region_fog() : 0, list, 0});
        }

        bool bind(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, u32 list)
        {
            const gpu::ReflectParams p = params(*rc.graph, d);
            const bool bound = pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash), upload_params(p));
            if (bound) { push(rc, d, list); }
            return bound;
        }

        // a thread per texel
        void dispatch(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, VkExtent2D extent)
        {
            if (!bind(rc, pipeline, d, 0)) { return; }
            vkCmdDispatch(rc.cmd, (extent.width + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP,
                          (extent.height + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP, 1);
        }

        // a list's entries
        void dispatch_list(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, u32 list)
        {
            if (!bind(rc, pipeline, d, list)) { return; }
            const VkBuffer lists = graph::buffer(*rc.graph, d.lists);
            vkCmdDispatchIndirect(rc.cmd, lists, list * 16);
            if (list != LIST_RAYS) { return; }
            push(rc, d, LIST_DENSE);
            vkCmdDispatchIndirect(rc.cmd, lists, LIST_DENSE * 16);
        }

        void record_lists_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            graph::clear_lists(rc, d.lists, LISTS);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, d.lists), d.listed_at, d.listed_size, 0u);
        }

        void record_lists(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, g_lists, d, graph::extent(*rc.graph, d.ray_b));
        }

        void record_trace(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const u32 switches = (d.regions ? 1u : 0u) | (d.fog ? 2u : 0u) | (d.sways ? 4u : 0u);
            dispatch_list(rc, pipelines::kernel(g_trace[d.mode], switches), d, LIST_RAYS);
        }

        void record_guides_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const VkClearColorValue zero{};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(rc.cmd, graph::image(*rc.graph, static_cast<const pass_t*>(data)->guides_out),
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        }

        void record_gather(const graph::record_ctx_t& rc, const void* data)
        { dispatch_list(rc, g_gather, *static_cast<const pass_t*>(data), LIST_GATHER); }

        void record_spread(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch_list(rc, pipelines::kernel(g_spread, d.regions ? 1u : 0u), d, LIST_RAYS);
        }

        void record_hiz(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            hiz::record(rc, d.depth, d.hiz, d.hiz_mips, graph::extent(*rc.graph, d.depth), true, d.view_hash);
        }

        void record_resolve(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch_list(rc, pipelines::kernel(g_resolve, d.regions ? 1u : 0u), d, LIST_TILES);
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
        g_trace[TAU_REFL_MODE_RAYS] = pipelines::find_family(TRACE, "cs_reflect_trace", {"regions", "fog", "sways"});
        g_trace[TAU_REFL_MODE_SSR] = pipelines::find_family(TRACE, "cs_reflect_trace_ssr", {"regions", "fog", "sways"});
        g_trace[TAU_REFL_MODE_HYBRID] =
            pipelines::find_family(TRACE, "cs_reflect_trace_hybrid", {"regions", "fog", "sways"});
        g_lists = pipelines::find(TRACE, "cs_reflect_lists");
        g_gather = pipelines::find(GATHER, "cs_reflect_gather");
        g_spread = pipelines::find_family(RESOLVE, "cs_reflect_spread", {"regions"});
        g_resolve = pipelines::find_family(RESOLVE, "cs_reflect_resolve", {"regions"});
        g_view = pipelines::find(RESOLVE, "cs_reflect_view");
    }

    void shutdown()
    {
        for (pipelines::family_h& h : g_trace) { h = {}; }
        g_lists = {};
        g_gather = {};
        g_spread = {};
        g_resolve = {};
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
            // read by the trace also without a temporal blend
            .hist_in = valid ? hist.previous : graph::image_h{},
            .hist_out = hist.current,
            .scale = scale,
            .flags = (s.resolve ? TAU_REFL_RESOLVE : 0u) | (temporal ? TAU_REFL_TEMPORAL : 0u) |
                     (debug.screen ? 0u : TAU_REFL_NO_SCREEN),
            .mode = mode,
            .ssr_thickness = s.ssr_thickness,
            // the history's seconds as frames at this frame rate
            .n_max = std::clamp(s.history / frame::history_dt(), 1.0f, TAU_REFL_HISTORY_MAX),
            .n_still = std::clamp(std::max(s.history, HISTORY_STILL) / frame::history_dt(), 1.0f, TAU_REFL_HISTORY_MAX),
            .changing = w.light_settling,
            .shadowed_lights = t.settings->graphics.gi.cache_shadowed_lights,
            .view_hash = view.name_hash,
            .regions = regions::active(t),
            .sways = t.vis_tiles.sway_lists,
            .fog = volumetrics::gi_rays(),
        };

        // a ray more per hit: not in the software walk
        if (mode != TAU_REFL_MODE_SSR && w.gi.cache.valid() && ctx.caps.ray_query)
        {
            d.gather =
                graph::create_image(g, "ReflectGather", {.format = VK_FORMAT_R32_UINT, .width = rw, .height = rh});
            d.gather_at = graph::create_image(g, "ReflectGatherAt",
                                              {.format = VK_FORMAT_R32G32B32A32_UINT, .width = rw, .height = rh});
            const history::pair_t guides =
                history::persistent_pair(g, t.history, GUIDES,
                                         {.format = VK_FORMAT_R32_UINT,
                                          .width = TAU_REFL_GUIDES_WIDTH,
                                          .height = TAU_REFL_GUIDES_HEIGHT,
                                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
            d.guides_in = guides.valid ? guides.previous : graph::image_h{};
            d.guides_out = guides.current;
        }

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

        // what reflects, first: often few pixels, scattered
        const u32 tw = (extent.width + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP;
        const u32 th = (extent.height + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP;
        const history::pair_t tiles = history::persistent_pair(
            g, t.history, TILES,
            {.format = VK_FORMAT_R32_UINT, .width = tw, .height = th, .usage = VK_IMAGE_USAGE_STORAGE_BIT});
        // without last frame's images both of the history's may hold anything
        d.tiles_in = valid && tiles.valid ? tiles.previous : graph::image_h{};
        d.tiles_out = tiles.current;
        const u64 groups =
            u64((rw + 2 * TAU_REFL_GROUP - 1) / TAU_REFL_GROUP) * ((rh + 2 * TAU_REFL_GROUP - 1) / TAU_REFL_GROUP);
        const u64 dense =
            u64((rw + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP) * ((rh + TAU_REFL_GROUP - 1) / TAU_REFL_GROUP);
        d.listed_at = 4 * (4 * LISTS + u64(rw) * rh + groups);
        d.listed_size = 4 * groups;
        d.lists = graph::create_buffer(g, "ReflectLists", {d.listed_at + d.listed_size + 4 * (u64(tw) * th + dense)});

        pass = graph::add_pass(g, "ReflectListsClear", &record_lists_clear, d);
        graph::use(g, pass, d.lists, access_e::TRANSFER_DST);

        pass = graph::add_pass(g, "ReflectLists", &record_lists, d);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, t.gbuffer.material, access_e::STORAGE_READ);
        if (d.tiles_in.valid()) { graph::use(g, pass, d.tiles_in, access_e::STORAGE_READ); }
        graph::use(g, pass, d.tiles_out, access_e::STORAGE_WRITE);
        graph::use(g, pass, d.ray_b, access_e::STORAGE_WRITE);
        graph::use(g, pass, d.lists, access_e::STORAGE_READ_WRITE);

        const auto use_lists = [&](graph::pass_h h)
        {
            graph::use(g, h, d.lists, access_e::INDIRECT);
            graph::use(g, h, d.lists, access_e::STORAGE_READ);
        };

        pass = graph::add_pass(g, "ReflectTrace", &record_trace, d);
        use_lists(pass);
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
        graph::use(g, pass, d.ray_b, access_e::STORAGE_READ_WRITE);
        visbuffer::use_drawn_lod(g, pass, w, t);
        hit_light::use(g, pass, w, t);
        // the hits' own reflections last frame
        if (d.hist_in.valid()) { graph::use(g, pass, d.hist_in, access_e::STORAGE_READ); }
        // the rays through the fog
        if (d.fog) { volumetrics::use_rays(g, pass, t, d.regions); }
        if (d.gather.valid())
        {
            graph::use(g, pass, d.gather, access_e::STORAGE_WRITE);
            graph::use(g, pass, d.gather_at, access_e::STORAGE_WRITE);

            pass = graph::add_pass(g, "ReflectGuidesClear", &record_guides_clear, d);
            graph::use(g, pass, d.guides_out, access_e::TRANSFER_DST);

            pass = graph::add_pass(g, "ReflectGather", &record_gather, d);
            use_lists(pass);
            if (d.guides_in.valid()) { graph::use(g, pass, d.guides_in, access_e::STORAGE_READ); }
            graph::use(g, pass, d.guides_out, access_e::STORAGE_READ_WRITE);
            for (const graph::image_h im : {d.gather, d.gather_at, d.ray_b})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
            graph::use(g, pass, d.ray_a, access_e::STORAGE_READ_WRITE);
            hit_light::use(g, pass, w, t);
        }

        // the rays as far around as a wide lobe reaches, ahead of the resolve's few
        if (s.resolve)
        {
            d.out = graph::create_image(g, "ReflectRaySpread",
                                        {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = rw, .height = rh});
            pass = graph::add_pass(g, "ReflectSpread", &record_spread, d);
            use_lists(pass);
            regions::use(g, pass, t);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            for (const graph::image_h im : {t.gbuffer.normal, d.ray_a, d.ray_b})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
            graph::use(g, pass, d.out, access_e::STORAGE_WRITE);
        }

        pass = graph::add_pass(g, "ReflectResolve", &record_resolve, d);
        use_lists(pass);
        regions::use(g, pass, t);
        visbuffer::use_drawn_lod(g, pass, w, t);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.material, d.ray_a, d.ray_b})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        if (d.out.valid()) { graph::use(g, pass, d.out, access_e::STORAGE_READ); }
        // a metal mirror's image moves in its own way: written for the anti-aliasing
        graph::use(g, pass, t.gbuffer.motion, access_e::STORAGE_READ_WRITE);
        if (d.hist_in.valid() && (d.flags & TAU_REFL_TEMPORAL) != 0)
        {
            graph::use(g, pass, d.prev_depth, access_e::SAMPLED);
            graph::use(g, pass, d.prev_normal, access_e::STORAGE_READ);
            graph::use(g, pass, d.hist_in, access_e::STORAGE_READ);
        }
        graph::use(g, pass, d.hist_out, access_e::STORAGE_WRITE);

        t.reflections = {.out = d.hist_out,
                         .rough_max = s.rough_max,
                         .metal_rough_max = std::max(s.metal_rough_max, s.rough_max),
                         .fade = s.fade};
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
        globals.refl_metal_rough_max = t.reflections.metal_rough_max;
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
        // the resolve's history test
        if (view == frame::debug_view_e::REFLECTION_HISTORY)
        {
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            graph::use(g, pass, t.vis, access_e::STORAGE_READ);
            if (t.vis_clusters.valid()) { graph::use(g, pass, t.vis_clusters, access_e::STORAGE_READ); }
            for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.motion})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
            if (d.hist_in.valid() && (d.flags & TAU_REFL_TEMPORAL) != 0)
            {
                graph::use(g, pass, d.prev_depth, access_e::SAMPLED);
                graph::use(g, pass, d.prev_normal, access_e::STORAGE_READ);
                graph::use(g, pass, d.hist_in, access_e::STORAGE_READ);
            }
        }
        graph::use(g, pass, color, access_e::STORAGE_WRITE);
    }
} // namespace tau::renderer::reflections
