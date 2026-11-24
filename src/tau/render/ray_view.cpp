#include "ray_view.h"

#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer::ray_view
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/ray_view.slang";
        constexpr u32_t GROUP_SIZE = 8;

        pipelines::pipeline_h g_pipeline;

        struct pass_t
        {
            graph::image_h color;
            graph::image_h hits;
            graph::image_h masked;
            graph::image_h instance;
            u32_t view_hash = 0;
            u32_t view = 0;
        };

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::RayViewParams params = {
                .color = graph::storage_id(*rc.graph, p.color),
                .hits = graph::storage_id(*rc.graph, p.hits),
                .masked = graph::storage_id(*rc.graph, p.masked),
                .view = p.view,
                .instance = graph::storage_id(*rc.graph, p.instance),
            };
            if (!pipelines::bind(rc.cmd, g_pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_buffer(&params, sizeof(params)).address, 0, 0, 0});

            const VkExtent2D extent = graph::extent(*rc.graph, p.color);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP_SIZE - 1) / GROUP_SIZE,
                          (extent.height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
        }
    } // namespace

    void init() { g_pipeline = pipelines::find(SHADER_PATH); }

    void shutdown() { g_pipeline = {}; }

    bool is_ray_view(frame::debug_view_e view)
    {
        switch (view)
        {
        case frame::debug_view_e::RAY_DISTANCE:
        case frame::debug_view_e::RAY_NORMAL:
        case frame::debug_view_e::RAY_INSTANCE: return true;
        case frame::debug_view_e::OFF: break;
        }
        return false;
    }

    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               frame::debug_view_e view)
    {
        if (!scene || scene::tlas_address(*scene) == 0 || !is_ray_view(view) || !t.scene_color.valid()) { return; }

        const VkExtent2D extent = graph::extent(g, t.scene_color);
        t.ray_hits = graph::create_image(
            g, "RayHits", {.format = VK_FORMAT_R32G32B32A32_SFLOAT, .width = extent.width, .height = extent.height});
        t.ray_masked = graph::create_image(
            g, "RayMasked", {.format = VK_FORMAT_R32_UINT, .width = extent.width, .height = extent.height});
        t.ray_instance = graph::create_image(
            g, "RayInstance", {.format = VK_FORMAT_R32_UINT, .width = extent.width, .height = extent.height});

        const pass_t data = {t.scene_color,  t.ray_hits, t.ray_masked,
                             t.ray_instance, view_hash,  static_cast<u32_t>(view)};
        const graph::pass_h pass = graph::add_pass(g, "RayView", &record, data);
        graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, t.ray_hits, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, t.ray_masked, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, t.ray_instance, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, scene::instances(*scene), graph::access_e::STORAGE_READ);
        graph::use(g, pass, geometry::parts(g), graph::access_e::STORAGE_READ);
        graph::use(g, pass, materials::rows(g), graph::access_e::STORAGE_READ);
    }
} // namespace tau::renderer::ray_view
