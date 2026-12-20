#include "dir_light_shadows.h"

#include "tau/render/geometry_cull.h"
#include "tau/render/history.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace tau::renderer::dir_light_shadows
{
    namespace
    {
        constexpr const char* SHADOWS_PATH = "engine://assets/shaders/dir_light_shadows.slang";
        pipelines::pipeline_h g_reduce;
        pipelines::pipeline_h g_fit;
        pipelines::pipeline_h g_opaque;
        pipelines::family_h g_masked;
        pipelines::pipeline_h g_view;
        pipelines::pipeline_h g_minmax;

        // a view's cascades: what its atlas and pyramid hold
        struct view_state_t
        {
            f32 last_lod_texels = -1.0f;
            bool reset = true;
            // the pyramid holds every quadrant as the atlas does: reduced in each frame the cascades rendered
            bool minmax_current = false;
            // this frame's passes, [first_pass, end_pass); the pyramid's among them
            bool built = false;
            bool minmax_built = false;
            u32 first_pass = 0;
            u32 end_pass = 0;
            // the casters the cached quadrants hold; also catches changes in frames that built no cascades
            const render_scene_t* casters_scene = nullptr;
            u64 casters_version = 0;
            u64 frame = 0;
        };
        history::view_map_t<view_state_t> g_views;

        struct reduce_pass_t
        {
            graph::buffer_h range;
            graph::image_h depth;
            // the region image (invalid: every pixel), the region whose pixels count (0: the view's own)
            graph::image_h ids;
            u32 region = 0;
            u32 view_hash = 0;
        };

        struct fit_pass_t
        {
            gpu::DirLightFitParams params;
            graph::buffer_h range;
            graph::buffer_h cascades;
            graph::image_h atlas;
            u32 view_hash = 0;
        };

        struct draw_pass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            graph::buffer_h cascades;
            VkDeviceAddress buckets = 0;
            u32 capacity[TAU_CULL_BUCKETS] = {};
            u32 mesh_groups_x = 0;
            u32 cascade = 0;
            u32 res = 0;
            u32 view_hash = 0;
        };

        struct minmax_pass_t
        {
            graph::image_h atlas;
            graph::image_h minmax;
            graph::buffer_h cascades;
            u32 view_hash = 0;
            // every quadrant, not only the rendered ones
            bool all = false;
        };

        struct view_pass_t
        {
            graph::image_h normal;
            graph::image_h depth;
            graph::image_h color;
            u32 view_hash = 0;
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
                .region_ids = r.ids.valid() ? graph::storage_id(g, r.ids) : TAU_BINDLESS_NONE,
                .region = r.region,
            };
            if (!pipelines::bind(rc, g_reduce, frame::view_globals_offset(r.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);
        }

        void record_fit(const graph::record_ctx_t& rc, const void* data)
        {
            const fit_pass_t& f = *static_cast<const fit_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::DirLightFitParams p = f.params;
            p.range = graph::address(g, f.range);
            p.cascades = graph::address(g, f.cascades);
            if (!pipelines::bind(rc, g_fit, frame::view_globals_offset(f.view_hash))) { return; }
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
                .offset = offsetof(gpu::DirLightCascades, renders) + VkDeviceSize(d.cascade) * 4,
            };
            vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
            const VkClearAttachment clear = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1.0f, 0}}};
            const VkClearRect rect = {scissor, 0, 1};
            vkCmdClearAttachments(rc.cmd, 1, &clear, 1, &rect);
            vkCmdEndConditionalRenderingEXT(rc.cmd);

            const u32 globals = frame::view_globals_offset(d.view_hash);

            const gpu::VisParams params = {
                .clusters = graph::address(g, d.clusters),
                .counters = graph::address(g, d.counters),
                .buckets = d.buckets,
                .mesh_groups_x = d.mesh_groups_x,
                .cascade = d.cascade,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            geometry_cull::draw_buckets(rc, {
                                                .opaque = g_opaque,
                                                .masked = g_masked,
                                                .counters = d.counters,
                                                .params = params_address,
                                                .capacity = d.capacity,
                                                .globals = globals,
                                            });
        }

        void record_minmax(const graph::record_ctx_t& rc, const void* data)
        {
            const minmax_pass_t& m = *static_cast<const minmax_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const u32 atlas_res = graph::extent(g, m.atlas).width;
            gpu::ShadowMinMaxParams p = {
                .cascades = graph::address(g, m.cascades),
                .atlas = graph::sampled_id(g, m.atlas),
                .atlas_res = atlas_res,
                .levels = TAU_DIR_LIGHT_MINMAX_LEVELS,
            };
            for (u32 l = 0; l < TAU_DIR_LIGHT_MINMAX_LEVELS; l++) { p.out[l] = graph::storage_id(g, m.minmax, l); }
            p.all = m.all ? 1u : 0u;
            if (!pipelines::bind(rc, g_minmax, frame::view_globals_offset(m.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const u32 tiles = atlas_res / TAU_SHADOW_MINMAX_TILE;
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
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        gpu::DirLightFitParams fit_params(view_state_t& vs, const render_scene_t& rs, const frame::render_view_t& view,
                                          const shadow_settings_t& s)
        {
            const u32 res = s.dir_light_resolution;
            gpu::DirLightFitParams p = {};
            p.inv_view = inverse(view.view);
            // no casters: an empty box around nothing
            const bool empty = rs.bounds_min.x > rs.bounds_max.x;
            p.bounds_min = empty ? vec4(0.0f, 0.0f, 0.0f, 0.0f) : vec4(rs.bounds_min, 0.0f);
            p.bounds_max = empty ? vec4(0.0f, 0.0f, 0.0f, 0.0f) : vec4(rs.bounds_max, 0.0f);
            p.direction = vec4(rs.dir_light.direction, 0.0f);
            p.tan_x = 1.0f / std::fabs(view.projection[0][0]);
            p.tan_y = 1.0f / std::fabs(view.projection[1][1]);
            p.near_z = view.projection[3][2];
            p.max_dist = std::max(rs.environment.shadow_distance * s.distance_scale, 1.0f);
            p.res = res;
            p.frame = static_cast<u32>(vs.frame);
            if (&rs != vs.casters_scene || rs.casters_version != vs.casters_version)
            {
                p.flags = TAU_DIR_LIGHT_FIT_CASTERS_CHANGED;
            }
            vs.casters_scene = &rs;
            vs.casters_version = rs.casters_version;
            p.split_lambda = s.split_lambda;
            return p;
        }

        struct maps_t
        {
            graph::image_h atlas;
            graph::buffer_h cascades;
            graph::image_h minmax;
        };

        // a set of cascades: the view's (region 0: its own pixels) or a view region's (key its view_hash: the globals
        // its cull and draws bind, its pixels by region); cut: nothing it held stays
        bool build_maps(graph::graph_t& g, const frame::view_targets_t& t, const render_scene_t& scene,
                        const frame::render_view_t& view, u32 key, u32 region, bool cut, view_state_t& vs, maps_t& out)
        {
            using graph::access_e;
            const view_settings_t& set = *t.settings;
            geometry_cull::view_t cv;
            vs.first_pass = graph::pass_count(g);
            if (!geometry_cull::begin_cascades(g, scene, set, key, cv)) { return false; }

            // whole min / max tiles per quadrant (settings::sanitize)
            const u32 res = set.graphics.shadows.dir_light_resolution;
            // contents and layout kept across frames: unchanged cascades are not drawn again; transfer for readbacks
            out.atlas = graph::persistent_image(g, "DirLightCascadeAtlas",
                                                {.format = ctx.depth_format,
                                                 .width = 2 * res,
                                                 .height = 2 * res,
                                                 .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
                                                key);
            out.cascades = graph::persistent_buffer(g, "DirLightCascades", {sizeof(gpu::DirLightCascades)}, key);

            // the visible depth range
            const graph::buffer_h range = graph::create_buffer(g, "DirLightDepthRange", {8});
            graph::pass_h pass = graph::add_pass(g, "DirLightDepthRangeClear", &record_range_clear, range);
            graph::use(g, pass, range, access_e::TRANSFER_DST);
            pass = graph::add_pass(g, "DirLightDepthReduce", &record_reduce,
                                   reduce_pass_t{range, t.scene_depth, t.regions.ids, region, t.view.name_hash});
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            regions::use(g, pass, t);
            graph::use(g, pass, range, access_e::STORAGE_READ_WRITE);

            fit_pass_t fit;
            fit.params = fit_params(vs, scene, view, set.graphics.shadows);
            // a cut or a load, or a new buffer or atlas that holds nothing fitted
            if (cut || vs.reset || set.graphics.shadows.lod_error_texels != vs.last_lod_texels ||
                graph::restarted(g, out.atlas) || graph::restarted(g, out.cascades))
            {
                fit.params.flags |= TAU_DIR_LIGHT_FIT_RESET;
            }
            vs.reset = false;
            vs.last_lod_texels = set.graphics.shadows.lod_error_texels;
            fit.range = range;
            fit.cascades = out.cascades;
            fit.atlas = out.atlas;
            fit.view_hash = key;
            pass = graph::add_pass(g, "DirLightFit", &record_fit, fit);
            graph::use(g, pass, range, access_e::STORAGE_READ);
            graph::use(g, pass, out.cascades, access_e::STORAGE_READ_WRITE);

            for (u32 c = 0; c < TAU_DIR_LIGHT_CASCADES; c++)
            {
                geometry_cull::cull_cascade(g, cv, c, out.cascades);
                draw_pass_t d;
                d.counters = cv.counters;
                d.clusters = cv.clusters;
                d.cascades = out.cascades;
                d.buckets = cv.buckets;
                std::copy(std::begin(cv.bucket_capacity), std::end(cv.bucket_capacity), d.capacity);
                d.mesh_groups_x = cv.mesh_groups_x;
                d.cascade = c;
                d.res = res;
                d.view_hash = key;
                pass = graph::add_pass(g, "DirLightCascadeDraw", &record_draw, d);
                graph::use(g, pass, out.atlas, access_e::DEPTH_WRITE, graph::load_e::LOAD);
                graph::use(g, pass, out.cascades, access_e::CONDITIONAL);
                graph::use(g, pass, out.cascades, access_e::STORAGE_READ);
                graph::use(g, pass, cv.counters, access_e::INDIRECT);
                graph::use(g, pass, cv.counters, access_e::STORAGE_READ);
                graph::use(g, pass, cv.clusters, access_e::STORAGE_READ);
                graph::use(g, pass, cv.instances, access_e::STORAGE_READ);
                graph::use(g, pass, cv.parts, access_e::STORAGE_READ);
                graph::use(g, pass, cv.materials, access_e::STORAGE_READ);
            }

            // PCSS's early-out; the quadrants that kept their casters keep their cells (a new pyramid, or one left out
            // while the cascades rendered, reduces every quadrant)
            vs.minmax_built = set.graphics.shadows.dir_light_filter == dir_light_filter_e::PCSS;
            if (!vs.minmax_built) { vs.minmax_current = false; }
            else
            {
                const u32 cells = 2 * res / TAU_DIR_LIGHT_MINMAX_CELL;
                out.minmax = graph::persistent_image(g, "DirLightShadowMinMax",
                                                     {.format = VK_FORMAT_R32G32_SFLOAT,
                                                      .width = cells,
                                                      .height = cells,
                                                      .mips = TAU_DIR_LIGHT_MINMAX_LEVELS,
                                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
                                                     key);
                const bool all = !vs.minmax_current || graph::restarted(g, out.minmax);
                pass = graph::add_pass(g, "DirLightShadowMinMax", &record_minmax,
                                       minmax_pass_t{out.atlas, out.minmax, out.cascades, key, all});
                graph::use(g, pass, out.atlas, access_e::SAMPLED);
                graph::use(g, pass, out.cascades, access_e::STORAGE_READ);
                graph::use(g, pass, out.minmax, access_e::STORAGE_READ_WRITE);
            }
            vs.built = true;
            vs.end_pass = graph::pass_count(g);
            return true;
        }
    } // namespace

    void init()
    {
        g_reduce = pipelines::find(SHADOWS_PATH, "cs_depth_reduce");
        g_fit = pipelines::find(SHADOWS_PATH, "cs_dir_light_fit");
        g_opaque = pipelines::find(SHADOWS_PATH, "ms_shadow");
        g_masked = pipelines::find_family(SHADOWS_PATH, "fs_shadow_masked");
        g_view = pipelines::find(SHADOWS_PATH, "cs_cascade_view");
        g_minmax = pipelines::find("engine://assets/shaders/shadow_minmax.slang", "cs_shadow_minmax");
    }

    void shutdown()
    {
        g_reduce = {};
        g_fit = {};
        g_opaque = {};
        g_masked = {};
        g_view = {};
        g_minmax = {};
        g_views.clear();
    }

    void restart()
    {
        g_views.for_each(
            [](view_state_t& vs)
            {
                vs.reset = true;
                vs.casters_scene = nullptr;
                vs.frame = 0;
            });
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const frame::render_view_t& view = t.view;
        const frame::debug_view_e debug_view = t.debug_view;
        using graph::access_e;
        t.dir_light = {};
        view_state_t& vs = g_views.get(view.name_hash);
        vs.built = false;
        vs.frame++;
        const view_settings_t& set = *t.settings;
        if (!scene || !w.lighting->dir_light || !w.lighting->dir_light_shadows ||
            !set.graphics.shadows.dir_light_maps || !t.scene_depth.valid())
        {
            return;
        }
        maps_t own;
        if (!build_maps(g, t, *scene, view, view.name_hash, 0, !t.history.valid, vs, own)) { return; }
        t.dir_light.atlas = own.atlas;
        t.dir_light.cascades = own.cascades;
        t.dir_light.minmax = own.minmax;

        // each region's own: its pixels through its camera
        if (set.graphics.shadows.region_cascades && t.regions.count > 0)
        {
            for (const regions::region_t& r : regions::list())
            {
                view_state_t& rs = g_views.get(r.view_hash);
                rs.built = false;
                rs.frame++;
                maps_t m;
                if (!build_maps(g, t, *scene, r.view, r.view_hash, r.id, !t.history.valid || r.cut, rs, m))
                {
                    continue;
                }
                t.dir_light.regions[r.id - 1] = {m.atlas, m.cascades, m.minmax};
                t.dir_light.region_count = std::max(t.dir_light.region_count, r.id);
            }
        }

        if (debug_view == frame::debug_view_e::SHADOW_CASCADES && t.scene_color.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "DirLightCascadeView", &record_view,
                                view_pass_t{t.gbuffer.normal, t.scene_depth, t.scene_color, view.name_hash});
            graph::use(g, pass, t.scene_color, access_e::STORAGE_WRITE);
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            regions::use(g, pass, t);
            use(g, pass, t.dir_light);
        }
    }

    void commit(const graph::graph_t& g)
    {
        g_views.for_each(
            [&g](view_state_t& vs)
            {
                if (!std::exchange(vs.built, false)) { return; }
                // the fit (it consumed the casters' change) or a quadrant's draw did not run: every quadrant again
                if (graph::failed(g, vs.first_pass, vs.end_pass))
                {
                    vs.reset = true;
                    vs.minmax_current = false;
                    return;
                }
                if (vs.minmax_built) { vs.minmax_current = true; }
            });
    }

    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        globals.dir_light_cascades = 0;
        globals.dir_light_atlas = 0;
        globals.dir_light_shadow_res = 0;
        globals.dir_light_contact_len = 0.0f;
        globals.dir_light_flags &= ~(TAU_DIR_LIGHT_MAPS | TAU_DIR_LIGHT_REGION_MAPS);
        globals.region_dir_lights = 0;
        if (!t.dir_light.atlas.valid()) { return; }
        globals.dir_light_cascades = graph::address(g, t.dir_light.cascades);
        globals.dir_light_atlas = graph::sampled_id(g, t.dir_light.atlas);
        globals.dir_light_shadow_res = graph::extent(g, t.dir_light.atlas).width / 2;
        globals.dir_light_contact_len = t.settings->graphics.shadows.contact_length;
        globals.dir_light_flags |= TAU_DIR_LIGHT_MAPS;
        if (t.dir_light.region_count > 0)
        {
            gpu::RegionDirLight table[TAU_REGIONS_MAX] = {};
            for (u32 i = 0; i < t.dir_light.region_count; i++)
            {
                const frame::view_targets_t::dir_light_t::region_maps_t& m = t.dir_light.regions[i];
                if (!m.atlas.valid()) { continue; }
                table[i] = {graph::address(g, m.cascades), graph::sampled_id(g, m.atlas),
                            m.minmax.valid() ? graph::sampled_id(g, m.minmax) : TAU_BINDLESS_NONE};
            }
            globals.region_dir_lights =
                upload_frame_data(table, t.dir_light.region_count * sizeof(gpu::RegionDirLight));
            globals.dir_light_flags |= TAU_DIR_LIGHT_REGION_MAPS;
        }
    }

    void fill_region_globals(const graph::graph_t& g, const frame::view_targets_t& t, u32 region,
                             gpu::GlobalData& globals)
    {
        if (region == 0 || region > t.dir_light.region_count) { return; }
        const frame::view_targets_t::dir_light_t::region_maps_t& m = t.dir_light.regions[region - 1];
        if (!m.atlas.valid()) { return; }
        globals.dir_light_cascades = graph::address(g, m.cascades);
        globals.dir_light_atlas = graph::sampled_id(g, m.atlas);
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t::dir_light_t& dir_light)
    {
        if (!dir_light.atlas.valid()) { return; }
        graph::use(g, pass, dir_light.atlas, graph::access_e::SAMPLED);
        graph::use(g, pass, dir_light.cascades, graph::access_e::STORAGE_READ);
        if (dir_light.minmax.valid()) { graph::use(g, pass, dir_light.minmax, graph::access_e::SAMPLED); }
        for (u32 i = 0; i < dir_light.region_count; i++)
        {
            const frame::view_targets_t::dir_light_t::region_maps_t& m = dir_light.regions[i];
            if (!m.atlas.valid()) { continue; }
            graph::use(g, pass, m.atlas, graph::access_e::SAMPLED);
            graph::use(g, pass, m.cascades, graph::access_e::STORAGE_READ);
            if (m.minmax.valid()) { graph::use(g, pass, m.minmax, graph::access_e::SAMPLED); }
        }
    }
} // namespace tau::renderer::dir_light_shadows
