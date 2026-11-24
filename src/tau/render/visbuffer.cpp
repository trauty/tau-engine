#include "visbuffer.h"

#include "tau/render/geometry_cull.h"
#include "tau/render/scene.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer::visbuffer
{
    namespace
    {
        constexpr const char* PREPASS_PATH = "engine://assets/shaders/vis_prepass.slang";
        constexpr const char* VIEW_PATH = "engine://assets/shaders/vis_view.slang";
        constexpr VkPipelineStageFlags2 RASTER_STAGES =
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

        pipelines::pipeline_h g_opaque;
        pipelines::class_pipelines_h g_masked;
        pipelines::pipeline_h g_view;

        struct prepass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            VkDeviceAddress buckets = 0;
            u32_t mesh_groups_x = 0;
            u32_t phase = 0;
            u32_t view_hash = 0;
            u32_t capacity[TAU_CULL_BUCKETS] = {};
        };

        struct view_pass_t
        {
            graph::buffer_h clusters;
            graph::image_h vis;
            graph::image_h depth;
            graph::image_h color;
            u32_t view = 0;
            u32_t view_hash = 0;
        };

        void record_prepass(const graph::record_ctx_t& rc, const void* data)
        {
            const prepass_t& p = *static_cast<const prepass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::VisParams params = {
                .clusters = graph::address(g, p.clusters),
                .counters = graph::address(g, p.counters),
                .buckets = p.buckets,
                .mesh_groups_x = p.mesh_groups_x,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            const VkBuffer args = graph::buffer(g, p.counters);
            pipelines::pipeline_h bound;
            for (u32_t b = 0; b < TAU_CULL_BUCKETS; b++)
            {
                if (p.capacity[b] == 0) { continue; }
                const u32_t kind = b % TAU_CULL_KINDS;
                const pipelines::pipeline_h pipeline = kind == 0 ? g_opaque : pipelines::variant(g_masked, kind - 1);
                if (!(pipeline == bound))
                {
                    if (!pipelines::bind(rc.cmd, pipeline, frame::view_globals_offset(p.view_hash))) { continue; }
                    bound = pipeline;
                }
                pipelines::set_raster(rc.cmd, static_cast<pipelines::raster_mode_e>(b / TAU_CULL_KINDS));
                pipelines::push(rc.cmd, {params_address, 0, b | p.phase << 8, 0});
                vkCmdDrawMeshTasksIndirectEXT(rc.cmd, args, geometry_cull::draw_args_offset(p.phase, b), 1, 12);
            }
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::VisViewParams params = {
                .clusters = graph::address(g, v.clusters),
                .vis = graph::storage_id(g, v.vis),
                .depth = graph::sampled_id(g, v.depth),
                .color = graph::storage_id(g, v.color),
                .view = v.view,
            };
            if (!pipelines::bind(rc.cmd, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        void add_prepass(graph::graph_t& g, const frame::targets_t& t, const geometry_cull::view_t& c, u32_t phase)
        {
            prepass_t data;
            data.counters = c.counters;
            data.clusters = c.clusters;
            data.buckets = c.buckets;
            data.mesh_groups_x = c.mesh_groups_x;
            data.phase = phase;
            data.view_hash = c.view_hash;
            std::copy(std::begin(c.bucket_capacity), std::end(c.bucket_capacity), data.capacity);
            const graph::pass_h pass =
                graph::add_pass(g, phase == 0 ? "VisPrepass" : "VisPrepassLate", &record_prepass, data);
            const graph::load_e load = phase == 0 ? graph::load_e::CLEAR : graph::load_e::LOAD;
            graph::use(g, pass, t.vis, graph::access_e::COLOR_WRITE, load);
            graph::use(g, pass, t.scene_depth, graph::access_e::DEPTH_WRITE, load);
            graph::use(g, pass, c.counters, graph::access_e::INDIRECT);
            graph::use(g, pass, c.counters, graph::access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, c.parts, graph::access_e::STORAGE_READ, RASTER_STAGES);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ, RASTER_STAGES);
        }
    } // namespace

    void init()
    {
        g_opaque = pipelines::find(PREPASS_PATH, "fs_vis");
        g_masked = pipelines::find_classes(PREPASS_PATH, "fs_vis_masked");
        g_view = pipelines::find(VIEW_PATH, "cs_vis_view");
        geometry_cull::init();
    }

    void shutdown()
    {
        geometry_cull::shutdown();
        g_opaque = {};
        g_masked = {};
        g_view = {};
    }

    bool is_vis_view(frame::debug_view_e view)
    {
        switch (view)
        {
        case frame::debug_view_e::VIS_INSTANCE:
        case frame::debug_view_e::VIS_MESHLET:
        case frame::debug_view_e::VIS_TRIANGLE:
        case frame::debug_view_e::VIS_LOD:
        case frame::debug_view_e::VIS_DEPTH:
        case frame::debug_view_e::VIS_PHASE: return true;
        default: return false;
        }
    }

    bool build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               frame::debug_view_e view)
    {
        if (!scene || !t.scene_depth.valid()) { return false; }
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        geometry_cull::view_t c;
        if (!geometry_cull::begin(g, *scene, view_hash, extent, c)) { return false; }

        VkClearValue none = {};
        none.color.uint32[0] = TAU_VIS_NONE;
        t.vis = graph::create_image(
            g, "VisBuffer",
            {.format = VK_FORMAT_R32_UINT, .width = extent.width, .height = extent.height, .clear = none});
        t.vis_clusters = c.clusters;

        geometry_cull::cull(g, c, 0);
        add_prepass(g, t, c, 0);
        geometry_cull::build_hiz(g, c, t.scene_depth);
        geometry_cull::cull(g, c, 1);
        add_prepass(g, t, c, 1);
        geometry_cull::build_hiz(g, c, t.scene_depth);
        geometry_cull::finish(g, c);

        if (is_vis_view(view) && t.scene_color.valid())
        {
            const view_pass_t data = {c.clusters, t.vis, t.scene_depth, t.scene_color, static_cast<u32_t>(view),
                                      view_hash};
            const graph::pass_h pass = graph::add_pass(g, "VisView", &record_view, data);
            graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
        }
        return true;
    }
} // namespace tau::renderer::visbuffer
