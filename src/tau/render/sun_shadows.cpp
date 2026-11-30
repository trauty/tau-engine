#include "sun_shadows.h"

#include "tau/render/geometry_cull.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tau::renderer::sun_shadows
{
    namespace
    {
        constexpr const char* SUN_PATH = "engine://assets/shaders/sun_shadows.slang";
        constexpr VkPipelineStageFlags2 RASTER_STAGES =
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

        pipelines::pipeline_h g_reduce;
        pipelines::pipeline_h g_fit;
        pipelines::pipeline_h g_opaque;
        pipelines::class_pipelines_h g_masked;
        pipelines::pipeline_h g_view;
        pipelines::pipeline_h g_minmax;

        // what the cascades were fitted against: another buffer or atlas starts over
        VkDeviceAddress g_last_cascades = 0;
        VkImage g_last_atlas = VK_NULL_HANDLE;
        // the pyramid the quadrants were reduced into: another one holds nothing yet
        VkImage g_last_minmax = VK_NULL_HANDLE;
        f32 g_last_lod_texels = -1.0f;
        bool g_reset = true;
        // the casters the cached quadrants hold; also catches changes in frames that built no cascades
        const render_scene_t* g_casters_scene = nullptr;
        u64_t g_casters_version = 0;
        u64_t g_frame = 0;

        struct reduce_pass_t
        {
            graph::buffer_h range;
            graph::image_h depth;
            u32_t view_hash = 0;
        };

        struct fit_pass_t
        {
            gpu::SunFitParams params;
            graph::buffer_h range;
            graph::buffer_h cascades;
            graph::image_h atlas;
            u32_t view_hash = 0;
        };

        struct draw_pass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            graph::buffer_h cascades;
            VkDeviceAddress buckets = 0;
            u32_t capacity[TAU_CULL_BUCKETS] = {};
            u32_t mesh_groups_x = 0;
            u32_t cascade = 0;
            u32_t res = 0;
            u32_t view_hash = 0;
        };

        struct minmax_pass_t
        {
            graph::image_h atlas;
            graph::image_h minmax;
            graph::buffer_h cascades;
            u32_t view_hash = 0;
        };

        struct view_pass_t
        {
            graph::image_h normal;
            graph::image_h depth;
            graph::image_h color;
            u32_t view_hash = 0;
        };

        void record_range_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h range = *static_cast<const graph::buffer_h*>(data);
            const VkBuffer b = graph::buffer(*rc.graph, range);
            vkCmdFillBuffer(rc.cmd, b, 0, 4, 0xFFFFFFFFu);
            vkCmdFillBuffer(rc.cmd, b, 4, 4, 0u);
        }

        void record_reduce(const graph::record_ctx_t& rc, const void* data)
        {
            const reduce_pass_t& r = *static_cast<const reduce_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkExtent2D extent = graph::extent(g, r.depth);
            const gpu::DepthReduceParams p = {
                .out = graph::address(g, r.range),
                .size = {extent.width, extent.height},
                .depth = graph::sampled_id(g, r.depth),
            };
            if (!pipelines::bind(rc.cmd, g_reduce, frame::view_globals_offset(r.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);
        }

        void record_fit(const graph::record_ctx_t& rc, const void* data)
        {
            const fit_pass_t& f = *static_cast<const fit_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::SunFitParams p = f.params;
            p.range = graph::address(g, f.range);
            p.cascades = graph::address(g, f.cascades);
            // a new buffer or atlas holds nothing fitted
            const VkImage atlas = graph::image(g, f.atlas);
            if (p.cascades != g_last_cascades || atlas != g_last_atlas) { p.flags |= TAU_SUN_FIT_RESET; }
            g_last_cascades = p.cascades;
            g_last_atlas = atlas;
            if (!pipelines::bind(rc.cmd, g_fit, frame::view_globals_offset(f.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, 1, 1, 1);
        }

        // the quadrant's clear (when the fit renders it), then its casters
        void record_draw(const graph::record_ctx_t& rc, const void* data)
        {
            const draw_pass_t& d = *static_cast<const draw_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const i32 x = static_cast<i32>((d.cascade & 1u) * d.res);
            const i32 y = static_cast<i32>((d.cascade >> 1u) * d.res);
            const VkViewport vp = {
                static_cast<f32>(x), static_cast<f32>(y), static_cast<f32>(d.res), static_cast<f32>(d.res), 0.0f, 1.0f};
            const VkRect2D scissor = {
                {x,     y    },
                {d.res, d.res}
            };
            vkCmdSetViewport(rc.cmd, 0, 1, &vp);
            vkCmdSetScissor(rc.cmd, 0, 1, &scissor);

            // a hardware clear keeps the depth compression a drawn clear loses
            const VkConditionalRenderingBeginInfoEXT cond = {
                .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                .buffer = graph::buffer(g, d.cascades),
                .offset = offsetof(gpu::SunCascades, renders) + VkDeviceSize(d.cascade) * 4,
            };
            vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
            const VkClearAttachment clear = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1.0f, 0}}};
            const VkClearRect rect = {scissor, 0, 1};
            vkCmdClearAttachments(rc.cmd, 1, &clear, 1, &rect);
            vkCmdEndConditionalRenderingEXT(rc.cmd);

            const u32_t globals = frame::view_globals_offset(d.view_hash);

            const gpu::VisParams params = {
                .clusters = graph::address(g, d.clusters),
                .counters = graph::address(g, d.counters),
                .buckets = d.buckets,
                .mesh_groups_x = d.mesh_groups_x,
                .cascade = d.cascade,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            const VkBuffer args = graph::buffer(g, d.counters);
            pipelines::pipeline_h bound;
            for (u32_t b = 0; b < TAU_CULL_BUCKETS; b++)
            {
                if (d.capacity[b] == 0) { continue; }
                const u32_t kind = b % TAU_CULL_KINDS;
                const pipelines::pipeline_h pipeline = kind == 0 ? g_opaque : pipelines::variant(g_masked, kind - 1);
                if (!(pipeline == bound))
                {
                    if (!pipelines::bind(rc.cmd, pipeline, globals)) { continue; }
                    bound = pipeline;
                }
                pipelines::push(rc.cmd, {params_address, 0, b, 0});
                vkCmdDrawMeshTasksIndirectEXT(rc.cmd, args, geometry_cull::draw_args_offset(0, b), 1, 12);
            }
        }

        void record_minmax(const graph::record_ctx_t& rc, const void* data)
        {
            const minmax_pass_t& m = *static_cast<const minmax_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const u32_t atlas_res = graph::extent(g, m.atlas).width;
            gpu::ShadowMinMaxParams p = {
                .cascades = graph::address(g, m.cascades),
                .atlas = graph::sampled_id(g, m.atlas),
                .atlas_res = atlas_res,
                .levels = TAU_SUN_MINMAX_LEVELS,
            };
            for (u32_t l = 0; l < TAU_SUN_MINMAX_LEVELS; l++) { p.out[l] = graph::storage_id(g, m.minmax, l); }
            const VkImage image = graph::image(g, m.minmax);
            p.all = image != g_last_minmax ? 1u : 0u;
            g_last_minmax = image;
            if (!pipelines::bind(rc.cmd, g_minmax, frame::view_globals_offset(m.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const u32_t tiles = atlas_res / TAU_SUN_MINMAX_TILE;
            vkCmdDispatch(rc.cmd, tiles, tiles, 1);
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::GbufferViewParams p = {};
            p.normal = graph::storage_id(g, v.normal);
            p.color = graph::storage_id(g, v.color);
            p.view = TAU_DEBUG_VIEW_SHADOW_CASCADES;
            p.depth = graph::sampled_id(g, v.depth);
            if (!pipelines::bind(rc.cmd, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        gpu::SunFitParams fit_params(const render_scene_t& rs, const frame::render_view_t& view)
        {
            const shadow_settings_t& s = settings::get().shadows;
            gpu::SunFitParams p = {};
            p.inv_view = inverse(view.view);
            // no casters: an empty box around nothing
            const bool empty = rs.bounds_min.x > rs.bounds_max.x;
            p.bounds_min = empty ? vec4(0.0f, 0.0f, 0.0f, 0.0f) : vec4(rs.bounds_min, 0.0f);
            p.bounds_max = empty ? vec4(0.0f, 0.0f, 0.0f, 0.0f) : vec4(rs.bounds_max, 0.0f);
            p.sun_dir = vec4(rs.sun.direction, 0.0f);
            p.tan_x = 1.0f / std::fabs(view.projection[0][0]);
            p.tan_y = 1.0f / std::fabs(view.projection[1][1]);
            p.near_z = view.projection[3][2];
            p.max_dist = std::max(rs.environment.shadow_distance * s.distance_scale, 1.0f);
            p.res = s.sun_resolution;
            p.frame = static_cast<u32_t>(g_frame);
            if (&rs != g_casters_scene || rs.casters_version != g_casters_version)
            {
                p.flags = TAU_SUN_FIT_CASTERS_CHANGED;
            }
            g_casters_scene = &rs;
            g_casters_version = rs.casters_version;
            p.split_lambda = s.split_lambda;
            return p;
        }
    } // namespace

    void init()
    {
        g_reduce = pipelines::find(SUN_PATH, "cs_depth_reduce");
        g_fit = pipelines::find(SUN_PATH, "cs_sun_fit");
        g_opaque = pipelines::find(SUN_PATH, "ms_shadow");
        g_masked = pipelines::find_classes(SUN_PATH, "fs_shadow_masked");
        g_view = pipelines::find(SUN_PATH, "cs_cascade_view");
        g_minmax = pipelines::find("engine://assets/shaders/shadow_minmax.slang", "cs_shadow_minmax");
        g_reset = true;
    }

    void shutdown()
    {
        g_reduce = {};
        g_fit = {};
        g_opaque = {};
        g_masked = {};
        g_view = {};
        g_minmax = {};
        g_last_cascades = 0;
        g_last_atlas = VK_NULL_HANDLE;
        g_last_minmax = VK_NULL_HANDLE;
        g_casters_scene = nullptr;
    }

    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const frame::render_view_t& view,
               frame::debug_view_e debug_view, bool reset)
    {
        using graph::access_e;
        t.sun = {};
        g_frame++;
        const graphics_settings_t& set = settings::get();
        if (!scene || !scene->sun.valid || !scene->sun.shadows || !set.lighting.sun || !set.shadows.sun_maps ||
            !t.scene_depth.valid())
        {
            return;
        }
        geometry_cull::view_t cv;
        if (!geometry_cull::begin_cascades(g, *scene, view.name_hash, cv)) { return; }

        // whole min / max tiles per quadrant
        const u32_t res = std::max(set.shadows.sun_resolution & ~(TAU_SUN_MINMAX_TILE - 1u), TAU_SUN_MINMAX_TILE);
        // contents and layout kept across frames: unchanged cascades are not drawn again
        t.sun.atlas = graph::persistent_image(
            g, "SunCascadeAtlas",
            {.format = ctx.depth_format,
             .width = 2 * res,
             .height = 2 * res,
             .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT});
        t.sun.cascades = graph::persistent_buffer(g, "SunCascades", {sizeof(gpu::SunCascades)});

        // the visible depth range
        const graph::buffer_h range = graph::create_buffer(g, "SunDepthRange", {8});
        graph::pass_h pass = graph::add_pass(g, "SunDepthRangeClear", &record_range_clear, range);
        graph::use(g, pass, range, access_e::TRANSFER_DST);
        pass =
            graph::add_pass(g, "SunDepthReduce", &record_reduce, reduce_pass_t{range, t.scene_depth, view.name_hash});
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, range, access_e::STORAGE_READ_WRITE);

        fit_pass_t fit;
        fit.params = fit_params(*scene, view);
        if (reset || g_reset || set.shadows.lod_error_texels != g_last_lod_texels)
        {
            fit.params.flags |= TAU_SUN_FIT_RESET;
        }
        g_reset = false;
        g_last_lod_texels = set.shadows.lod_error_texels;
        fit.range = range;
        fit.cascades = t.sun.cascades;
        fit.atlas = t.sun.atlas;
        fit.view_hash = view.name_hash;
        pass = graph::add_pass(g, "SunFit", &record_fit, fit);
        graph::use(g, pass, range, access_e::STORAGE_READ);
        graph::use(g, pass, t.sun.cascades, access_e::STORAGE_READ_WRITE);

        for (u32_t c = 0; c < TAU_SUN_CASCADES; c++)
        {
            geometry_cull::cull_cascade(g, cv, c, t.sun.cascades);
            draw_pass_t d;
            d.counters = cv.counters;
            d.clusters = cv.clusters;
            d.cascades = t.sun.cascades;
            d.buckets = cv.buckets;
            std::copy(std::begin(cv.bucket_capacity), std::end(cv.bucket_capacity), d.capacity);
            d.mesh_groups_x = cv.mesh_groups_x;
            d.cascade = c;
            d.res = res;
            d.view_hash = view.name_hash;
            pass = graph::add_pass(g, "SunCascadeDraw", &record_draw, d);
            graph::use(g, pass, t.sun.atlas, access_e::DEPTH_WRITE, graph::load_e::LOAD);
            graph::use(g, pass, t.sun.cascades, access_e::CONDITIONAL);
            graph::use(g, pass, t.sun.cascades, access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, cv.counters, access_e::INDIRECT);
            graph::use(g, pass, cv.counters, access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, cv.clusters, access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, cv.instances, access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, cv.parts, access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, cv.materials, access_e::STORAGE_READ, RASTER_STAGES);
        }

        // PCSS's early-out; the quadrants that kept their casters keep their cells
        if (set.shadows.sun_filter == sun_filter_e::PCSS)
        {
            const u32_t cells = 2 * res / TAU_SUN_MINMAX_CELL;
            t.sun.minmax = graph::persistent_image(g, "SunShadowMinMax",
                                                   {.format = VK_FORMAT_R32G32_SFLOAT,
                                                    .width = cells,
                                                    .height = cells,
                                                    .mips = TAU_SUN_MINMAX_LEVELS,
                                                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
            pass = graph::add_pass(g, "SunShadowMinMax", &record_minmax,
                                   minmax_pass_t{t.sun.atlas, t.sun.minmax, t.sun.cascades, view.name_hash});
            graph::use(g, pass, t.sun.atlas, access_e::SAMPLED);
            graph::use(g, pass, t.sun.cascades, access_e::STORAGE_READ);
            graph::use(g, pass, t.sun.minmax, access_e::STORAGE_READ_WRITE);
        }

        if (debug_view == frame::debug_view_e::SHADOW_CASCADES && t.scene_color.valid())
        {
            pass = graph::add_pass(g, "SunCascadeView", &record_view,
                                   view_pass_t{t.gbuffer.normal, t.scene_depth, t.scene_color, view.name_hash});
            graph::use(g, pass, t.scene_color, access_e::STORAGE_WRITE);
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            use(g, pass, t.sun);
        }
    }

    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals)
    {
        globals.sun_cascades = 0;
        globals.sun_atlas = 0;
        globals.sun_shadow_res = 0;
        globals.sun_contact_len = 0.0f;
        globals.sun_flags &= ~TAU_SUN_MAPS;
        if (!t.sun.atlas.valid()) { return; }
        globals.sun_cascades = graph::address(g, t.sun.cascades);
        globals.sun_atlas = graph::sampled_id(g, t.sun.atlas);
        globals.sun_shadow_res = graph::extent(g, t.sun.atlas).width / 2;
        globals.sun_contact_len = settings::get().shadows.contact_length;
        globals.sun_flags |= TAU_SUN_MAPS;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t::sun_t& sun)
    {
        if (!sun.atlas.valid()) { return; }
        graph::use(g, pass, sun.atlas, graph::access_e::SAMPLED);
        graph::use(g, pass, sun.cascades, graph::access_e::STORAGE_READ);
        if (sun.minmax.valid()) { graph::use(g, pass, sun.minmax, graph::access_e::SAMPLED); }
    }

    bool is_view(frame::debug_view_e view) { return view == frame::debug_view_e::SHADOW_CASCADES; }
} // namespace tau::renderer::sun_shadows
