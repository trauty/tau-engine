#include "hiz.h"

#include "tau/render/frame.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>

namespace tau::renderer::hiz
{
    namespace { pipelines::pipeline_h g_reduce; }

    void init() { g_reduce = pipelines::find("engine://assets/shaders/hiz.slang", "cs_hiz_reduce"); }

    void shutdown() { g_reduce = {}; }

    u32_t mip_count(VkExtent2D extent, u32_t max_mips)
    {
        const u32_t size = std::max(std::max((extent.width + 1) / 2, (extent.height + 1) / 2), 1u);
        u32_t mips = 1;
        while ((size >> mips) > 0) { mips++; }
        return std::min(mips, max_mips);
    }

    VkExtent2D image_extent(VkExtent2D extent, u32_t mips)
    {
        const u32_t step = 1u << (std::max(mips, 1u) - 1);
        const auto pad = [step](u32_t size) { return (std::max((size + 1) / 2, 1u) + step - 1) / step * step; };
        return {pad(extent.width), pad(extent.height)};
    }

    void record(const graph::record_ctx_t& rc, graph::image_h depth, graph::image_h hiz, u32_t mips, VkExtent2D extent,
                bool closest, u32_t view_hash)
    {
        if (!pipelines::bind(rc.cmd, g_reduce, frame::view_globals_offset(view_hash))) { return; }
        u32_t src_w = extent.width;
        u32_t src_h = extent.height;
        for (u32_t first = 0; first < mips; first += TAU_HIZ_PASS_MIPS)
        {
            gpu::HizParams params = {
                .src = first == 0 ? graph::sampled_id(*rc.graph, depth) : graph::storage_id(*rc.graph, hiz, first - 1),
                .from_depth = first == 0 ? 1u : 0u,
                .src_size = {src_w, src_h},
                .count = std::min(mips - first, TAU_HIZ_PASS_MIPS),
                .closest = closest ? 1u : 0u,
            };
            for (u32_t i = 0; i < params.count; i++)
            {
                src_w = std::max((src_w + 1) / 2, 1u);
                src_h = std::max((src_h + 1) / 2, 1u);
                params.dst[i] = graph::storage_id(*rc.graph, hiz, first + i);
                params.dst_size[i] = {src_w, src_h};
            }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (params.dst_size[0].x + 15) / 16, (params.dst_size[0].y + 15) / 16, 1);
            if (first + TAU_HIZ_PASS_MIPS < mips)
            {
                const VkMemoryBarrier2 barrier = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                };
                const VkDependencyInfo dep = {
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1,
                    .pMemoryBarriers = &barrier,
                };
                vkCmdPipelineBarrier2(rc.cmd, &dep);
            }
        }
    }
} // namespace tau::renderer::hiz
