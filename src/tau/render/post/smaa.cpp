#include "smaa.h"

#include "tau/containers/flat_map.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/static_image.h"

#include <smaa/AreaTex.h>
#include <smaa/SearchTex.h>

namespace tau::renderer::smaa
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/smaa.slang";
        constexpr const char* T2X_PATH = "engine://assets/shaders/smaa_t2x.slang";
        constexpr VkFormat DISPLAY_FORMAT = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        // the pair's names (string literals: the graph keeps them for the frame)
        constexpr const char* FRAME_NAME = "SmaaFrame";
        constexpr const char* SPEED_NAME = "SmaaSpeed";

        pipelines::pipeline_h g_edges;
        pipelines::pipeline_h g_weights;
        pipelines::pipeline_h g_blend;
        pipelines::pipeline_h g_t2x;
        static_image::image_t g_area;
        static_image::image_t g_search;
        // per view: the frame T2x last ran (its pair holds that frame), freed when the mode leaves T2x
        flat_map_t<u64_t> g_t2x_frame;
        u32_t g_input_override = BINDLESS_NULL_HANDLE;

        struct pass_t
        {
            pipelines::pipeline_h pipeline;
            gpu::SmaaParams params;
            u32_t view_hash;
            graph::image_h color, edges, weights, out, motion, speed, prev, prev_speed, resolved;
        };

        u32_t sampled(const graph::graph_t& g, graph::image_h h)
        { return h.valid() ? graph::sampled_id(g, h) : BINDLESS_NULL_HANDLE; }

        u32_t storage(const graph::graph_t& g, graph::image_h h)
        { return h.valid() ? graph::storage_id(g, h) : BINDLESS_NULL_HANDLE; }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::SmaaParams params = p.params;
            params.color = g_input_override != BINDLESS_NULL_HANDLE ? g_input_override : sampled(g, p.color);
            // the pass that writes the edges or the weights holds them as storage
            params.edges = p.out.index == p.edges.index ? storage(g, p.edges) : sampled(g, p.edges);
            params.weights = p.out.index == p.weights.index ? storage(g, p.weights) : sampled(g, p.weights);
            params.out = storage(g, p.out);
            params.motion = sampled(g, p.motion);
            params.prev = sampled(g, p.prev);
            params.prev_speed = sampled(g, p.prev_speed);
            params.speed = storage(g, p.speed);
            params.resolved = storage(g, p.resolved);
            if (!pipelines::bind(rc.cmd, p.pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, p.out);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }
    } // namespace

    void init()
    {
        g_edges = pipelines::find(SHADER_PATH, "cs_smaa_edges");
        g_weights = pipelines::find(SHADER_PATH, "cs_smaa_weights");
        g_blend = pipelines::find(SHADER_PATH, "cs_smaa_blend");
        g_t2x = pipelines::find(T2X_PATH, "cs_smaa_t2x");
        g_area = static_image::create(
            {
                .name = "SMAA area", .format = VK_FORMAT_R8G8_UNORM, .extent = {AREATEX_WIDTH, AREATEX_HEIGHT, 1}
        },
            areaTexBytes);
        g_search = static_image::create(
            {
                .name = "SMAA search", .format = VK_FORMAT_R8_UNORM, .extent = {SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, 1}
        },
            searchTexBytes);
        if (!g_area.valid() || !g_search.valid()) { TAU_LOG_ERROR("RENDERER", "No SMAA tables: SMAA stays off"); }
    }

    void shutdown()
    {
        g_edges = {};
        g_weights = {};
        g_blend = {};
        g_t2x = {};
        static_image::destroy(g_area);
        static_image::destroy(g_search);
        g_t2x_frame.clear();
    }

    void set_input_override(u32_t sampled_id) { g_input_override = sampled_id; }

    vec2 t2x_jitter(u64_t frame)
    {
        // SMAA's two T2x positions, the subsample indices follow the sign (build)
        return (frame & 1u) != 0u ? vec2(-0.25f, -0.25f) : vec2(0.25f, 0.25f);
    }

    graph::image_h build(graph::graph_t& g, const input_t& in)
    {
        const bool t2x = in.mode == aa_mode_e::SMAA_T2X;
        if (!t2x && g_t2x_frame.find(in.view_hash))
        {
            history::release_pair(g, in.view_hash, FRAME_NAME);
            history::release_pair(g, in.view_hash, SPEED_NAME);
            g_t2x_frame.erase(in.view_hash);
        }
        if (in.mode == aa_mode_e::OFF || !in.display.valid() || !g_area.valid() || !g_search.valid() ||
            (t2x && !in.motion.valid()))
        {
            return in.display;
        }

        const VkExtent2D extent = graph::extent(g, in.display);
        const auto desc = [&](VkFormat format) -> graph::image_desc_t
        { return {.format = format, .width = extent.width, .height = extent.height}; };

        gpu::SmaaParams params = {};
        params.rt_metrics = vec4(1.0f / static_cast<f32>(extent.width), 1.0f / static_cast<f32>(extent.height),
                                 static_cast<f32>(extent.width), static_cast<f32>(extent.height));
        if (t2x)
        {
            // the geometry right and down (+): SMAA's first T2x subsample, up and left: its second
            const f32 s = in.jitter.x > 0.0f ? 1.0f : 2.0f;
            params.subsample = vec4(s, s, s, 0.0f);
        }
        params.area = g_area.id();
        params.search = g_search.id();

        const graph::image_h edges = graph::create_image(g, "SmaaEdges", desc(VK_FORMAT_R8G8_UNORM));
        const graph::image_h weights = graph::create_image(g, "SmaaWeights", desc(VK_FORMAT_R8G8B8A8_UNORM));

        pass_t e = {.pipeline = g_edges, .params = params, .view_hash = in.view_hash};
        e.color = in.display;
        e.edges = edges;
        e.out = edges;
        graph::pass_h pass = graph::add_pass(g, "SmaaEdges", &record, e);
        graph::use(g, pass, in.display, graph::access_e::SAMPLED);
        graph::use(g, pass, edges, graph::access_e::STORAGE_WRITE);

        pass_t w = {.pipeline = g_weights, .params = params, .view_hash = in.view_hash};
        w.edges = edges;
        w.weights = weights;
        w.out = weights;
        pass = graph::add_pass(g, "SmaaWeights", &record, w);
        graph::use(g, pass, edges, graph::access_e::SAMPLED);
        graph::use(g, pass, weights, graph::access_e::STORAGE_WRITE);

        if (!t2x)
        {
            const graph::image_h out = graph::create_image(g, "SmaaImage", desc(DISPLAY_FORMAT));
            pass_t b = {.pipeline = g_blend, .params = params, .view_hash = in.view_hash};
            b.color = in.display;
            b.weights = weights;
            b.out = out;
            pass = graph::add_pass(g, "SmaaBlend", &record, b);
            graph::use(g, pass, in.display, graph::access_e::SAMPLED);
            graph::use(g, pass, weights, graph::access_e::SAMPLED);
            graph::use(g, pass, out, graph::access_e::STORAGE_WRITE);
            return out;
        }

        // this frame's blend beside last frame's: a pair per view, the speed (sqrt(5 |velocity|), SMAA's alpha) in
        // its own R8 pair (RGB10A2 keeps 2 bits of alpha)
        const history::pair_t frame =
            history::persistent_pair(g, in.view_hash, FRAME_NAME, "PrevSmaaFrame",
                                     {.format = DISPLAY_FORMAT,
                                      .width = extent.width,
                                      .height = extent.height,
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
                                     in.history);
        const history::pair_t speed =
            history::persistent_pair(g, in.view_hash, SPEED_NAME, "PrevSmaaSpeed",
                                     {.format = VK_FORMAT_R8_UNORM,
                                      .width = extent.width,
                                      .height = extent.height,
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
                                     in.history);
        const u64_t now = frame::frame_number();
        const u64_t* last = g_t2x_frame.find(in.view_hash);
        // last frame's pair holds last frame's blend: not after a cut, a resize or a frame without T2x
        const bool resolve = in.history.valid && last && *last + 1 == now;
        g_t2x_frame[in.view_hash] = now;

        // blended, kept, and resolved with last frame's in one pass
        const graph::image_h out = graph::create_image(g, "SmaaImage", desc(DISPLAY_FORMAT));
        pass_t b = {.pipeline = g_t2x, .params = params, .view_hash = in.view_hash};
        b.color = in.display;
        b.weights = weights;
        b.motion = in.motion;
        b.out = frame.current;
        b.speed = speed.current;
        b.resolved = out;
        if (resolve)
        {
            b.prev = frame.previous;
            b.prev_speed = speed.previous;
        }
        pass = graph::add_pass(g, "SmaaT2x", &record, b);
        graph::use(g, pass, in.display, graph::access_e::SAMPLED);
        graph::use(g, pass, weights, graph::access_e::SAMPLED);
        graph::use(g, pass, in.motion, graph::access_e::SAMPLED);
        graph::use(g, pass, frame.current, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, speed.current, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, out, graph::access_e::STORAGE_WRITE);
        if (resolve)
        {
            graph::use(g, pass, frame.previous, graph::access_e::SAMPLED);
            graph::use(g, pass, speed.previous, graph::access_e::SAMPLED);
        }
        return out;
    }
} // namespace tau::renderer::smaa
