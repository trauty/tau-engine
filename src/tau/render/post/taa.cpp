#include "taa.h"

#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/settings.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"

namespace tau::renderer::taa
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/taa.slang";
        // the pair's name (a string literal: the graph keeps it for the frame)
        constexpr const char* HISTORY_NAME = "TaaColor";

        pipelines::pipeline_h g_resolve;
        // the history pair is allocated
        bool g_allocated = false;

        struct pass_t
        {
            u32_t view_hash = 0;
            bool accumulate = false;
            graph::image_h color, depth, motion, prev_depth, history, out;
        };

        u32_t sampled(const graph::graph_t& g, graph::image_h h)
        { return h.valid() ? graph::sampled_id(g, h) : BINDLESS_NULL_HANDLE; }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::TaaParams params = {
                .color = sampled(g, p.color),
                .depth = sampled(g, p.depth),
                .motion = sampled(g, p.motion),
                .prev_depth = sampled(g, p.prev_depth),
                .history = sampled(g, p.history),
                .out = graph::storage_id(g, p.out),
                .accumulate = p.accumulate ? 1u : 0u,
            };
            if (!pipelines::bind(rc.cmd, g_resolve, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, p.out);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }
    } // namespace

    void init() { g_resolve = pipelines::find(SHADER_PATH, "cs_taa"); }

    void shutdown()
    {
        g_resolve = {};
        g_allocated = false;
    }

    graph::image_h build(graph::graph_t& g, graph::image_h hdr, const aa::view_t& view)
    {
        if (view.mode != aa_mode_e::TAA && g_allocated)
        {
            history::release_pair(g, HISTORY_NAME);
            g_allocated = false;
        }
        if (view.mode != aa_mode_e::TAA || !hdr.valid() || !view.motion.valid() || !view.depth.valid()) { return hdr; }
        ZoneScoped;

        const VkExtent2D extent = graph::extent(g, hdr);
        const history::pair_t hist =
            history::persistent_pair(g, view.history, HISTORY_NAME, "PrevTaaColor",
                                     {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                      .width = extent.width,
                                      .height = extent.height,
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        g_allocated = true;

        // last frame's pair holds last frame's output: not after a cut, a resize or a frame without TAA
        const bool reproject = hist.valid && view.prev_depth.valid();
        const pass_t d = {
            .view_hash = view.history.view_hash,
            .accumulate = settings::get().aa.taa_accumulate,
            .color = hdr,
            .depth = view.depth,
            .motion = view.motion,
            .prev_depth = reproject ? view.prev_depth : graph::image_h{},
            .history = reproject ? hist.previous : graph::image_h{},
            .out = hist.current,
        };
        const graph::pass_h pass = graph::add_pass(g, "TaaResolve", &record, d);
        graph::use(g, pass, d.color, graph::access_e::SAMPLED);
        graph::use(g, pass, d.depth, graph::access_e::SAMPLED);
        graph::use(g, pass, d.motion, graph::access_e::SAMPLED);
        if (reproject)
        {
            graph::use(g, pass, d.prev_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, d.history, graph::access_e::SAMPLED);
        }
        graph::use(g, pass, d.out, graph::access_e::STORAGE_WRITE);
        return d.out;
    }
} // namespace tau::renderer::taa
