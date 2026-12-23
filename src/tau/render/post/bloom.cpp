#include "bloom.h"

#include "tau/render/frame.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::bloom
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/bloom.slang";
        // a level's texel at most, as a share of the view's height: the widest level's glow spans about a fifth of it
        constexpr f32 WIDEST_TEXEL = 4.0f / 45.0f;
        constexpr u32 MAX_LEVELS = 8;

        struct bloom_t
        {
            graph::image_h hdr;
            graph::image_h chain;
            VkExtent2D sizes[MAX_LEVELS] = {};
            // a level's share of the coarser ones' mix
            f32 coarser[MAX_LEVELS] = {};
            u32 levels = 0;
            u32 view_hash = 0;
        };

        pipelines::pipeline_h g_first;
        pipelines::pipeline_h g_down;
        pipelines::pipeline_h g_up;

        void dispatch(const graph::record_ctx_t& rc, gpu::BloomParams p, VkExtent2D src, VkExtent2D dst)
        {
            p.src_size = {src.width, src.height};
            p.dst_size = {dst.width, dst.height};
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (dst.width + 7) / 8, (dst.height + 7) / 8, 1);
        }

        void record_bloom(const graph::record_ctx_t& rc, const void* data)
        {
            const bloom_t& b = *static_cast<const bloom_t*>(data);
            const u32 globals = frame::view_globals_offset(b.view_hash);
            const auto level = [&](u32 i) { return graph::storage_id(*rc.graph, b.chain, i); };
            if (!pipelines::bind(rc, g_first, globals)) { return; }
            dispatch(rc, {.src = graph::sampled_id(*rc.graph, b.hdr), .dst = level(0)}, graph::extent(*rc.graph, b.hdr),
                     b.sizes[0]);
            if (b.levels == 1 || !pipelines::bind(rc, g_down, globals)) { return; }
            for (u32 i = 1; i < b.levels; i++)
            {
                graph::compute_barrier(rc.cmd);
                dispatch(rc, {.src = level(i - 1), .dst = level(i)}, b.sizes[i - 1], b.sizes[i]);
            }
            if (!pipelines::bind(rc, g_up, globals)) { return; }
            for (u32 i = b.levels - 1; i-- > 0;)
            {
                // a level is read by the one below it, then written by its own mix
                graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                dispatch(rc, {.src = level(i + 1), .dst = level(i), .coarser = b.coarser[i]}, b.sizes[i + 1],
                         b.sizes[i]);
            }
        }
    } // namespace

    void init()
    {
        g_first = pipelines::find(SHADER_PATH, "cs_bloom_first");
        g_down = pipelines::find(SHADER_PATH, "cs_bloom_down");
        g_up = pipelines::find(SHADER_PATH, "cs_bloom_up");
    }

    void shutdown()
    {
        g_first = {};
        g_down = {};
        g_up = {};
    }

    result_t build(graph::graph_t& g, graph::image_h hdr, const view_bloom_t& bloom, u32 view_hash)
    {
        if (!hdr.valid() || bloom.strength <= 0.0f) { return {}; }
        const VkExtent2D extent = graph::extent(g, hdr);
        bloom_t b = {.hdr = hdr, .view_hash = view_hash};

        // octaves from the first level's texel to the widest: the same glow at any resolution, the last level fading in
        const f32 widest = WIDEST_TEXEL * static_cast<f32>(extent.height);
        const f32 octaves = std::max(std::log2(widest / static_cast<f32>(TEXEL)), 0.0f);
        b.levels = std::min(static_cast<u32>(std::ceil(octaves)) + 1u, MAX_LEVELS);

        // each octave's weight against the one below it: 0.5: equal, light falling off with the distance squared
        const f32 ratio = std::exp2(2.0f * std::clamp(bloom.radius, 0.0f, 1.0f) - 1.0f);
        f32 below = 0.0f;
        for (u32 i = b.levels; i-- > 0;)
        {
            const f32 fade = std::clamp(octaves + 1.0f - static_cast<f32>(i), 0.0f, 1.0f);
            const f32 weight = std::pow(ratio, static_cast<f32>(i)) * fade;
            b.coarser[i] = below + weight > 0.0f ? below / (below + weight) : 0.0f;
            below += weight;
        }

        VkExtent2D size = {(extent.width + TEXEL - 1) / TEXEL, (extent.height + TEXEL - 1) / TEXEL};
        for (u32 i = 0; i < b.levels; i++)
        {
            b.sizes[i] = size;
            size = {(size.width + 1) / 2, (size.height + 1) / 2};
        }
        // Vulkan's levels round down: padded until each holds its rounded-up size
        const u32 step = 1u << (b.levels - 1);
        b.chain = graph::create_image(g, "Bloom",
                                      {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                       .width = (b.sizes[0].width + step - 1) / step * step,
                                       .height = (b.sizes[0].height + step - 1) / step * step,
                                       .mips = b.levels,
                                       .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});

        const graph::pass_h pass = graph::add_pass(g, "Bloom", &record_bloom, b);
        graph::use(g, pass, hdr, graph::access_e::SAMPLED);
        graph::use(g, pass, b.chain, graph::access_e::STORAGE_WRITE);
        return {b.chain, b.sizes[0]};
    }
} // namespace tau::renderer::bloom
