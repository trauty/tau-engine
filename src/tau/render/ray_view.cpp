#include "ray_view.h"

#include "tau/asset.h"
#include "tau/assets/shader.h"
#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer::ray_view
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/ray_view.slang";
        constexpr u32_t GROUP_SIZE = 8;

        asset_t<shader_t> g_shader;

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
            const shader_t* shader = assets::get(g_shader);
            const VkPipeline pipeline = shader ? shader->get_pipeline(pipeline_variant_e::FORWARD) : VK_NULL_HANDLE;
            if (pipeline == VK_NULL_HANDLE) { return; }

            const gpu::RayViewParams params = {
                .color = graph::storage_id(*rc.graph, p.color),
                .hits = graph::storage_id(*rc.graph, p.hits),
                .masked = graph::storage_id(*rc.graph, p.masked),
                .view = p.view,
                .instance = graph::storage_id(*rc.graph, p.instance),
            };
            const frame_upload_t uploaded = upload_frame_buffer(&params, sizeof(params));

            vkCmdBindPipeline(rc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            const u32_t view_offset = frame::view_globals_offset(p.view_hash);
            const VkDescriptorSet sets[] = {bindless::global_set(), bindless::frame_set()};
            vkCmdBindDescriptorSets(rc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shader->pipeline_layout, 0, 2, sets, 1,
                                    &view_offset);
            const gpu::PushConstants pc = {uploaded.address, 0, 0, 0};
            vkCmdPushConstants(rc.cmd, shader->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(gpu::PushConstants), &pc);

            const VkExtent2D extent = graph::extent(*rc.graph, p.color);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP_SIZE - 1) / GROUP_SIZE,
                          (extent.height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
        }
    } // namespace

    void init()
    {
        if (ctx.caps.ray_query) { g_shader = assets::pin(assets::load<shader_t>(SHADER_PATH)); }
    }

    void shutdown()
    {
        if (g_shader.is_valid()) { assets::unpin(g_shader); }
        g_shader = {};
    }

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
        if (!ctx.caps.ray_query || !scene || scene::tlas_address(*scene) == 0 || !is_ray_view(view) ||
            !t.scene_color.valid())
        {
            return;
        }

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
