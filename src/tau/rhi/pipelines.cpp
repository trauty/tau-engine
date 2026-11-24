#include "pipelines.h"

#include "tau/asset.h"
#include "tau/assets/shader.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/swapchain.h"
#include "tau/vfs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::renderer::pipelines
{
    namespace
    {
        using steady_t = std::chrono::steady_clock;

        struct slot_t
        {
            u64_t content_hash = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        };

        // slot 0 unused, so a zero handle is none
        std::mutex g_mutex;
        std::vector<slot_t> g_slots(1);
        std::unordered_map<std::string, u32_t> g_by_path;
        VkPipelineLayout g_layout = VK_NULL_HANDLE;
        bool g_frozen = false;
        std::atomic<u32_t> g_late = 0;

        f64 ms_since(steady_t::time_point start)
        { return std::chrono::duration<f64, std::milli>(steady_t::now() - start).count(); }

        VkShaderModule create_module(const std::vector<u32_t>& code)
        {
            if (code.empty()) { return VK_NULL_HANDLE; }

            VkShaderModuleCreateInfo info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize = code.size() * sizeof(u32_t);
            info.pCode = code.data();

            VkShaderModule module = VK_NULL_HANDLE;
            if (vkCreateShaderModule(ctx.device, &info, nullptr, &module) != VK_SUCCESS)
            {
                TAU_LOG_ERROR("PIPELINES", "Failed to create a shader module");
                return VK_NULL_HANDLE;
            }
            return module;
        }

        struct modules_t
        {
            VkShaderModule vert = VK_NULL_HANDLE;
            VkShaderModule frag = VK_NULL_HANDLE;
            VkShaderModule comp = VK_NULL_HANDLE;

            void create(const shader_file_t& file)
            {
                vert = create_module(file.vert_spirv);
                frag = create_module(file.frag_spirv);
                comp = create_module(file.comp_spirv);
            }

            void destroy()
            {
                for (VkShaderModule m : {vert, frag, comp})
                {
                    if (m != VK_NULL_HANDLE) { vkDestroyShaderModule(ctx.device, m, nullptr); }
                }
            }
        };

        VkBlendFactor src_factor(blend_mode_e blend, bool alpha)
        {
            switch (blend)
            {
            case blend_mode_e::TRANSPARENT_ALPHA: return alpha ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA;
            case blend_mode_e::TRANSPARENT_ADD: return VK_BLEND_FACTOR_ONE;
            case blend_mode_e::TRANSPARENT_MULT: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
            case blend_mode_e::SOLID: break;
            }
            return VK_BLEND_FACTOR_ONE;
        }

        VkBlendFactor dst_factor(blend_mode_e blend)
        {
            switch (blend)
            {
            case blend_mode_e::TRANSPARENT_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case blend_mode_e::TRANSPARENT_ADD: return VK_BLEND_FACTOR_ONE;
            case blend_mode_e::TRANSPARENT_MULT:
            case blend_mode_e::SOLID: break;
            }
            return VK_BLEND_FACTOR_ZERO;
        }

        // translates the cooked description
        VkPipeline create_pipeline(const shader_pipeline_desc_t& d, const modules_t& m, const std::string& shader_path)
        {
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkResult result = VK_ERROR_UNKNOWN;
            const steady_t::time_point start = steady_t::now();

            if (m.comp != VK_NULL_HANDLE)
            {
                const VkComputePipelineCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                              .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                              .module = m.comp,
                              .pName = SHADER_ENTRY_COMPUTE},
                    .layout = g_layout,
                };
                result = vkCreateComputePipelines(ctx.device, ctx.pipeline_cache, 1, &info, nullptr, &pipeline);
            }
            else
            {
                VkPipelineShaderStageCreateInfo stages[2] = {
                    {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .stage = VK_SHADER_STAGE_VERTEX_BIT,
                     .module = m.vert,
                     .pName = SHADER_ENTRY_VERTEX  },
                    {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                     .module = m.frag,
                     .pName = SHADER_ENTRY_FRAGMENT},
                };
                const u32_t stage_count = d.has_fragment ? 2u : 1u;
                if (m.vert == VK_NULL_HANDLE || (stage_count == 2 && stages[1].module == VK_NULL_HANDLE))
                {
                    TAU_LOG_ERROR("PIPELINES", "{} lacks the code for one of its pipelines", shader_path);
                    return VK_NULL_HANDLE;
                }

                VkFormat color_formats[PIPELINE_MAX_COLOR_TARGETS];
                for (u32_t i = 0; i < d.color_count; i++)
                {
                    const VkFormat f = static_cast<VkFormat>(d.color_formats[i]);
                    color_formats[i] = f == VK_FORMAT_UNDEFINED ? swapchain::state().format : f;
                }
                const VkPipelineRenderingCreateInfo rendering = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                    .colorAttachmentCount = d.color_count,
                    .pColorAttachmentFormats = d.color_count > 0 ? color_formats : nullptr,
                    .depthAttachmentFormat = d.depth_attachment ? ctx.depth_format : VK_FORMAT_UNDEFINED,
                };

                const VkPipelineVertexInputStateCreateInfo vertex_input = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                    .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                };
                const VkPipelineViewportStateCreateInfo viewport = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                    .viewportCount = 1,
                    .scissorCount = 1,
                };
                const VkPipelineRasterizationStateCreateInfo raster = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                    .polygonMode = VK_POLYGON_MODE_FILL,
                    .cullMode = d.cull_mode,
                    .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                    .lineWidth = 1.0f,
                };
                const VkPipelineMultisampleStateCreateInfo multisample = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                    .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
                };
                const VkPipelineDepthStencilStateCreateInfo depth = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                    .depthTestEnable = d.depth_test ? VK_TRUE : VK_FALSE,
                    .depthWriteEnable = d.depth_write ? VK_TRUE : VK_FALSE,
                    .depthCompareOp = static_cast<VkCompareOp>(d.depth_compare),
                };

                const bool blending = d.blend != blend_mode_e::SOLID;
                const VkPipelineColorBlendAttachmentState attachment = {
                    .blendEnable = blending ? VK_TRUE : VK_FALSE,
                    .srcColorBlendFactor = src_factor(d.blend, false),
                    .dstColorBlendFactor = dst_factor(d.blend),
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = src_factor(d.blend, true),
                    .dstAlphaBlendFactor = dst_factor(d.blend),
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                      VK_COLOR_COMPONENT_A_BIT,
                };
                VkPipelineColorBlendAttachmentState attachments[PIPELINE_MAX_COLOR_TARGETS];
                for (u32_t i = 0; i < d.color_count; i++) { attachments[i] = attachment; }
                const VkPipelineColorBlendStateCreateInfo blend = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                    .attachmentCount = d.color_count,
                    .pAttachments = d.color_count > 0 ? attachments : nullptr,
                };

                const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                const VkPipelineDynamicStateCreateInfo dynamic = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                    .dynamicStateCount = 2,
                    .pDynamicStates = dynamic_states,
                };

                const VkGraphicsPipelineCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                    .pNext = &rendering,
                    .stageCount = stage_count,
                    .pStages = stages,
                    .pVertexInputState = &vertex_input,
                    .pInputAssemblyState = &input_assembly,
                    .pViewportState = &viewport,
                    .pRasterizationState = &raster,
                    .pMultisampleState = &multisample,
                    .pDepthStencilState = &depth,
                    .pColorBlendState = &blend,
                    .pDynamicState = &dynamic,
                    .layout = g_layout,
                };
                result = vkCreateGraphicsPipelines(ctx.device, ctx.pipeline_cache, 1, &info, nullptr, &pipeline);
            }

            note_pipeline_created(ms_since(start));
            if (result != VK_SUCCESS)
            {
                TAU_LOG_ERROR("PIPELINES", "Failed to create the pipeline of {} (VkResult {})", shader_path,
                              static_cast<i32>(result));
                return VK_NULL_HANDLE;
            }
            device::name(pipeline, VK_OBJECT_TYPE_PIPELINE, shader_path.c_str());
            return pipeline;
        }

        VkPipelineBindPoint bind_point_of(const shader_file_t& file)
        { return file.header.is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS; }

        VkPipeline build_one(const std::string& path, const shader_file_t& file)
        {
            modules_t modules;
            modules.create(file);
            const VkPipeline pipeline = create_pipeline(file.pipelines[0], modules, path);
            modules.destroy();
            return pipeline;
        }

        // g_mutex held; the slot's old pipeline retired
        pipeline_h install(const std::string& path, const shader_file_t& file, VkPipeline pipeline)
        {
            const auto it = g_by_path.find(path);
            u32_t index = 0;
            if (it == g_by_path.end())
            {
                index = static_cast<u32_t>(g_slots.size());
                g_slots.emplace_back();
                g_by_path.emplace(path, index);
            }
            else
            {
                index = it->second;
            }

            slot_t& slot = g_slots[index];
            if (slot.pipeline != VK_NULL_HANDLE) { deletion::retire(deletion::pipeline(slot.pipeline)); }
            slot.content_hash = file.content_hash;
            slot.pipeline = pipeline;
            slot.bind_point = bind_point_of(file);
            return {index};
        }

        // g_mutex held; none: not built or out of date
        pipeline_h current(const std::string& path, u64_t content_hash)
        {
            const auto it = g_by_path.find(path);
            if (it == g_by_path.end() || g_slots[it->second].content_hash != content_hash) { return {}; }
            return {it->second};
        }

        struct pending_t
        {
            std::string path;
            shader_file_t file;
            modules_t modules;
            VkPipeline pipeline = VK_NULL_HANDLE;
        };
    } // namespace

    void init()
    {
        const VkDescriptorSetLayout sets[] = {bindless::global_layout(), bindless::frame_layout()};
        const VkPushConstantRange push_constant = {
            .stageFlags = VK_SHADER_STAGE_ALL,
            .offset = 0,
            .size = sizeof(gpu::PushConstants),
        };
        const VkPipelineLayoutCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 2,
            .pSetLayouts = sets,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_constant,
        };
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &info, nullptr, &g_layout));
        device::name(g_layout, VK_OBJECT_TYPE_PIPELINE_LAYOUT, "Pipeline layout");

        build_all();
    }

    void build_all()
    {
        const steady_t::time_point start = steady_t::now();

        std::vector<std::unique_ptr<pending_t>> pending;
        for (const auto& [path, guid] : assets::locations())
        {
            if (!assets::path_is<shader_t>(path)) { continue; }

            const std::string cooked = assets::cooked_path(get_type_id<shader_t>(), path);
            if (!vfs::exists(cooked)) { continue; }

            auto p = std::make_unique<pending_t>();
            p->path = path;
            if (!read_shader_file(cooked, p->file)) { continue; }
            // material classes: no code of their own
            if (p->file.pipelines.empty()) { continue; }
            {
                std::scoped_lock lock(g_mutex);
                if (current(path, p->file.content_hash).valid()) { continue; }
            }

            p->modules.create(p->file);
            pending.push_back(std::move(p));
        }

        // cache + device internally synced, one shader per job
        jobs::counter_t counter;
        std::unique_ptr<pending_t>* items = pending.data();
        jobs::dispatch(
            static_cast<u32_t>(pending.size()), 1,
            [items](u32_t begin, u32_t end)
            {
                for (u32_t i = begin; i < end; i++)
                {
                    pending_t& s = *items[i];
                    s.pipeline = create_pipeline(s.file.pipelines[0], s.modules, s.path);
                }
            },
            &counter);
        jobs::wait(&counter);

        std::scoped_lock lock(g_mutex);
        for (const std::unique_ptr<pending_t>& p : pending)
        {
            p->modules.destroy();
            install(p->path, p->file, p->pipeline);
        }

        if (!pending.empty())
        {
            TAU_LOG_INFO("PIPELINES", "Built {} pipelines in {:.1f} ms", pending.size(), ms_since(start));
        }
    }

    pipeline_h acquire(std::string_view shader_path, const shader_file_t& file)
    {
        if (file.pipelines.empty()) { return {}; }

        const std::string path(shader_path);
        {
            std::scoped_lock lock(g_mutex);
            if (const pipeline_h h = current(path, file.content_hash); h.valid()) { return h; }
            if (g_frozen)
            {
                g_late.fetch_add(1, std::memory_order_relaxed);
                TAU_LOG_WARN("PIPELINES", "Building the pipeline of {} after startup", path);
            }
        }

        // built unlocked: recording keeps reading the other slots
        const VkPipeline pipeline = build_one(path, file);

        std::scoped_lock lock(g_mutex);
        // another thread installed the same file meanwhile
        if (const pipeline_h h = current(path, file.content_hash); h.valid())
        {
            if (pipeline != VK_NULL_HANDLE) { deletion::retire(deletion::pipeline(pipeline)); }
            return h;
        }
        const bool rebuilt = g_by_path.contains(path);
        const pipeline_h h = install(path, file, pipeline);
        if (rebuilt) { TAU_LOG_INFO("PIPELINES", "Rebuilt the pipeline of {}", path); }
        return h;
    }

    pipeline_h find(std::string_view shader_path)
    {
        {
            std::scoped_lock lock(g_mutex);
            const auto it = g_by_path.find(std::string(shader_path));
            if (it != g_by_path.end()) { return {it->second}; }
        }

        shader_file_t file;
        if (!read_shader_file(assets::cooked_path(get_type_id<shader_t>(), shader_path), file)) { return {}; }
        return acquire(shader_path, file);
    }

    void refresh(std::string_view shader_path)
    {
        const std::string cooked = assets::cooked_path(get_type_id<shader_t>(), shader_path);
        if (!vfs::exists(cooked)) { return; }

        shader_file_t file;
        if (read_shader_file(cooked, file)) { acquire(shader_path, file); }
    }

    VkPipeline get(pipeline_h h)
    {
        std::scoped_lock lock(g_mutex);
        return h.index < g_slots.size() ? g_slots[h.index].pipeline : VK_NULL_HANDLE;
    }

    VkPipelineLayout layout() { return g_layout; }

    bool bind(VkCommandBuffer cmd, pipeline_h h, u32_t view_offset)
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        {
            std::scoped_lock lock(g_mutex);
            if (h.index >= g_slots.size()) { return false; }
            pipeline = g_slots[h.index].pipeline;
            bind_point = g_slots[h.index].bind_point;
        }
        if (pipeline == VK_NULL_HANDLE) { return false; }

        vkCmdBindPipeline(cmd, bind_point, pipeline);
        const VkDescriptorSet sets[] = {bindless::global_set(), bindless::frame_set()};
        vkCmdBindDescriptorSets(cmd, bind_point, g_layout, 0, 2, sets, 1, &view_offset);
        return true;
    }

    void push(VkCommandBuffer cmd, const gpu::PushConstants& pc)
    { vkCmdPushConstants(cmd, g_layout, VK_SHADER_STAGE_ALL, 0, sizeof(gpu::PushConstants), &pc); }

    void freeze()
    {
        std::scoped_lock lock(g_mutex);
        g_frozen = true;
    }

    u32_t late_count() { return g_late.load(std::memory_order_relaxed); }

    void shutdown()
    {
        std::scoped_lock lock(g_mutex);
        for (const slot_t& slot : g_slots)
        {
            if (slot.pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(ctx.device, slot.pipeline, nullptr); }
        }
        g_slots.assign(1, {});
        g_by_path.clear();
        if (g_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(ctx.device, g_layout, nullptr); }
        g_layout = VK_NULL_HANDLE;
        g_frozen = false;
        g_late = 0;
    }
} // namespace tau::renderer::pipelines
