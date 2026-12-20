#include "dir_light_shadow_filter.h"

#include "tau/render/dir_light_shadows.h"
#include "tau/render/history.h"
#include "tau/render/regions.h"
#include "tau/render/settings.h"
#include "tau/render/visbuffer.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::renderer::dir_light_shadow_filter
{
    namespace
    {
        constexpr const char* FILTER_PATH = "engine://assets/shaders/dir_light_shadow_filter.slang";

        // switch: the view's regions
        pipelines::family_h g_vis;
        pipelines::family_h g_temporal;
        pipelines::family_h g_spatial;
        pipelines::pipeline_h g_view;

        enum class kind_e : u8
        {
            VIS,
            TEMPORAL,
            SPATIAL,
        };

        struct filter_pass_t
        {
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h motion;
            graph::image_h prev_depth;
            graph::image_h prev_normal;
            graph::image_h raw;
            graph::image_h hist_in;
            graph::image_h hist_out;
            graph::image_h out;
            graph::image_h minmax;
            // the drawn level's ray offset
            visbuffer::drawn_lod_t lod;
            u32 flags = 0;
            f32 n_max = 1.0f;
            u32 view_hash = 0;
            kind_e kind = kind_e::VIS;
            bool regions = false;
        };

        struct view_pass_t
        {
            graph::image_h vis;
            graph::image_h normal;
            graph::image_h depth;
            graph::image_h color;
            visbuffer::drawn_lod_t lod;
            u32 view_hash = 0;
        };

        void record_filter(const graph::record_ctx_t& rc, const void* data)
        {
            const filter_pass_t& f = *static_cast<const filter_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkExtent2D extent = graph::extent(g, f.depth);
            gpu::DirLightVisParams p = {
                .depth = graph::sampled_id(g, f.depth),
                .normal = graph::storage_id(g, f.normal),
                .motion = graph::storage_id(g, f.motion),
                .prev_depth = graph::sampled_id(g, f.prev_depth),
                .prev_normal = graph::storage_id(g, f.prev_normal),
                .raw = graph::storage_id(g, f.raw),
                .hist_in = graph::storage_id(g, f.hist_in),
                .hist_out = graph::storage_id(g, f.hist_out),
                .out = graph::storage_id(g, f.out),
                .minmax = graph::sampled_id(g, f.minmax),
                .flags = f.flags,
                .n_max = f.n_max,
                .vis = visbuffer::drawn_lod_vis(g, f.lod),
                .clusters = visbuffer::drawn_lod_clusters(g, f.lod),
            };
            pipelines::pipeline_h pipeline = pipelines::kernel(g_vis, f.regions ? 1u : 0u);
            if (f.kind == kind_e::TEMPORAL) { pipeline = pipelines::kernel(g_temporal, f.regions ? 1u : 0u); }
            else if (f.kind == kind_e::SPATIAL) { pipeline = pipelines::kernel(g_spatial, f.regions ? 1u : 0u); }
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(f.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::GbufferViewParams p = {};
            p.albedo = graph::storage_id(g, v.vis);
            p.normal = graph::storage_id(g, v.normal);
            p.color = graph::storage_id(g, v.color);
            p.view = TAU_DEBUG_VIEW_DIR_LIGHT_VISIBILITY;
            p.depth = graph::sampled_id(g, v.depth);
            p.vis = visbuffer::drawn_lod_vis(g, v.lod);
            p.clusters = visbuffer::drawn_lod_clusters(g, v.lod);
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // PCSS per pixel, the temporal history, the optional spatial pass: sets t.dir_light.vis
        void add_filter(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
                        const frame::render_view_t& view, const shadow_settings_t& s)
        {
            using graph::access_e;
            const VkExtent2D extent = graph::extent(g, t.scene_depth);
            const history::pair_t hist = history::persistent_pair(g, t.history, "DirLightVisHistory",
                                                                  {.format = VK_FORMAT_R16G16_SFLOAT,
                                                                   .width = extent.width,
                                                                   .height = extent.height,
                                                                   .usage = VK_IMAGE_USAGE_STORAGE_BIT});

            filter_pass_t f;
            f.depth = t.scene_depth;
            f.normal = t.gbuffer.normal;
            f.motion = t.gbuffer.motion;
            f.raw = graph::create_image(
                g, "DirLightVisRaw",
                {.format = VK_FORMAT_R16G16_SFLOAT, .width = extent.width, .height = extent.height});
            f.hist_out = hist.current;
            f.minmax = t.dir_light.minmax;
            f.flags = s.pcss_spatial ? TAU_DIR_LIGHT_VIS_WIDTH : 0u;
            f.n_max = std::clamp(s.pcss_history / frame::history_dt(), 1.0f, 64.0f);
            f.view_hash = view.name_hash;
            f.lod = visbuffer::drawn_lod(t);
            f.regions = regions::active(t);
            if (hist.valid)
            {
                f.prev_depth = t.prev.depth;
                f.prev_normal = t.prev.normal;
                f.hist_in = hist.previous;
                f.flags |= TAU_DIR_LIGHT_VIS_HISTORY;
            }

            f.kind = kind_e::VIS;
            graph::pass_h pass = graph::add_pass(g, "DirLightVisibility", &record_filter, f);
            regions::use(g, pass, t);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, f.raw, access_e::STORAGE_WRITE);
            dir_light_shadows::use(g, pass, t.dir_light);
            visbuffer::use_drawn_lod(g, pass, w, t);
            // the shadow rays' alpha test
            frame::use_tables(g, pass, w);

            f.kind = kind_e::TEMPORAL;
            pass = graph::add_pass(g, "DirLightVisTemporal", &record_filter, f);
            regions::use(g, pass, t);
            graph::use(g, pass, f.raw, access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, t.gbuffer.motion, access_e::STORAGE_READ);
            graph::use(g, pass, hist.current, access_e::STORAGE_WRITE);
            if (hist.valid)
            {
                graph::use(g, pass, t.prev.depth, access_e::SAMPLED);
                graph::use(g, pass, t.prev.normal, access_e::STORAGE_READ);
                graph::use(g, pass, hist.previous, access_e::STORAGE_READ);
            }
            t.dir_light.vis = hist.current;

            if (s.pcss_spatial)
            {
                f.kind = kind_e::SPATIAL;
                f.out = graph::create_image(
                    g, "DirLightVisFiltered",
                    {.format = VK_FORMAT_R16_SFLOAT, .width = extent.width, .height = extent.height});
                pass = graph::add_pass(g, "DirLightVisSpatial", &record_filter, f);
                regions::use(g, pass, t);
                graph::use(g, pass, f.raw, access_e::STORAGE_READ);
                graph::use(g, pass, hist.current, access_e::STORAGE_READ);
                graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
                graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
                graph::use(g, pass, f.out, access_e::STORAGE_WRITE);
                t.dir_light.vis = f.out;
            }
        }
    } // namespace

    void init()
    {
        g_vis = pipelines::find_family(FILTER_PATH, "cs_dir_light_vis", {"regions"});
        g_temporal = pipelines::find_family(FILTER_PATH, "cs_dir_light_temporal", {"regions"});
        g_spatial = pipelines::find_family(FILTER_PATH, "cs_dir_light_spatial", {"regions"});
        g_view = pipelines::find(FILTER_PATH, "cs_dir_light_vis_view");
    }

    void shutdown()
    {
        g_vis = {};
        g_temporal = {};
        g_spatial = {};
        g_view = {};
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const frame::render_view_t& view = t.view;
        const frame::debug_view_e debug_view = t.debug_view;
        using graph::access_e;
        t.dir_light.vis = {};
        if (!t.gbuffer.normal.valid()) { return; }
        const shadow_settings_t& s = t.settings->graphics.shadows;
        if (s.dir_light_filter == dir_light_filter_e::PCSS && t.dir_light.atlas.valid())
        {
            add_filter(g, w, t, view, s);
        }

        // without the filter: the inline PCF or the ray, evaluated by the view itself
        if (debug_view == frame::debug_view_e::DIR_LIGHT_VISIBILITY && t.scene_color.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "DirLightVisView", &record_view,
                                view_pass_t{t.dir_light.vis, t.gbuffer.normal, t.scene_depth, t.scene_color,
                                            visbuffer::drawn_lod(t), view.name_hash});
            graph::use(g, pass, t.scene_color, access_e::STORAGE_WRITE);
            if (t.dir_light.vis.valid()) { graph::use(g, pass, t.dir_light.vis, access_e::STORAGE_READ); }
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            dir_light_shadows::use(g, pass, t.dir_light);
            visbuffer::use_drawn_lod(g, pass, w, t);
            frame::use_tables(g, pass, w);
        }
    }
} // namespace tau::renderer::dir_light_shadow_filter
