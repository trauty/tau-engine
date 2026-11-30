#include "lighting.h"

#include "tau/render/light_grid.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"

namespace tau::renderer::lighting
{
    namespace
    {
        constexpr const char* DIRECT_PATH = "engine://assets/shaders/direct_light.slang";

        pipelines::pipeline_h g_direct;

        struct direct_pass_t
        {
            frame::targets_t::gbuffer_t gbuffer;
            frame::targets_t::lights_t lights;
            graph::image_h depth;
            graph::image_h out;
            u32_t view_hash = 0;
        };

        void record_direct(const graph::record_ctx_t& rc, const void* data)
        {
            const direct_pass_t& d = *static_cast<const direct_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::DirectLightParams p = {
                .albedo = graph::sampled_id(g, d.gbuffer.albedo),
                .normal = graph::storage_id(g, d.gbuffer.normal),
                .material = graph::storage_id(g, d.gbuffer.material),
                .emissive = graph::storage_id(g, d.gbuffer.emissive),
                .depth = graph::sampled_id(g, d.depth),
                .out_hdr = graph::storage_id(g, d.out),
                .lights = light_grid::refs(g, d.lights),
            };
            if (!pipelines::bind(rc.cmd, g_direct, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }
    } // namespace

    void init() { g_direct = pipelines::find(DIRECT_PATH, "cs_direct_light"); }

    void shutdown() { g_direct = {}; }

    bool build(graph::graph_t& g, const frame::targets_t& t, u32_t view_hash)
    {
        if (!t.gbuffer.albedo.valid() || !t.scene_color.valid()) { return false; }
        const direct_pass_t data = {t.gbuffer, t.lights, t.scene_depth, t.scene_color, view_hash};
        const graph::pass_h pass = graph::add_pass(g, "DirectLight", &record_direct, data);
        light_grid::use(g, pass, t.lights);
        for (const graph::image_h h : {t.gbuffer.normal, t.gbuffer.material, t.gbuffer.emissive})
        {
            graph::use(g, pass, h, graph::access_e::STORAGE_READ);
        }
        // decoded by the sRGB view
        graph::use(g, pass, t.gbuffer.albedo, graph::access_e::SAMPLED);
        graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
        graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        return true;
    }
} // namespace tau::renderer::lighting
