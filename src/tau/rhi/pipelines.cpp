#include "pipelines.h"

#include "tau/asset.h"
#include "tau/assets/class_list_format.h"
#include "tau/assets/shader.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tau::renderer::pipelines
{
    namespace
    {
        using steady_t = std::chrono::steady_clock;

        struct slot_t
        {
            // display_name()
            std::string name;
            u64 content_hash = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        };

        // what the cooked kernels say about an entry
        struct entry_info_t
        {
            // its switches in declaration order: bit i of a kernel's switches
            std::vector<std::string> switches;
            bool classes = false;

            bool operator==(const entry_info_t&) const = default;
        };

        // an entry's kernels by the caller's switch bits and class id, resolved against g_version
        struct family_t
        {
            std::string path;
            std::string entry;
            // the caller's switch names: its bit i is the file's bit to_file[i]
            std::vector<std::string> names;
            std::array<u8, SHADER_SWITCHES_MAX> to_file = {};
            // the names matched the file's; else no kernels
            bool matched = false;
            bool classes = false;
            // the kind of its class parameter
            class_kind_e kind = class_kind_e::MATERIAL;
            u64 version = 0;
            // by switches x class id, by switches for an entry without a class parameter
            std::vector<u32> slots;
        };

        // slot 0 unused, so a zero handle is none; the same for families
        std::mutex g_mutex;
        std::vector<slot_t> g_slots(1);
        // path, entry, switches and class name joined by '|'
        std::unordered_map<std::string, u32> g_by_key;
        // path and entry joined by '|'
        std::unordered_map<std::string, entry_info_t> g_entries;
        std::vector<family_t> g_families(1);
        std::unordered_map<std::string, u32> g_family_by_key;
        // by class_kind_e, in id order
        std::array<std::vector<std::string>, static_cast<size_t>(class_kind_e::COUNT)> g_class_names;
        // the class list, an entry or a slot changed: families resolve anew
        u64 g_version = 1;
        VkPipelineLayout g_layout = VK_NULL_HANDLE;
        bool g_frozen = false;
        std::atomic<u32> g_late = 0;
        // the first build_all ran
        bool g_built = false;
        // find() before it: path and entry, checked by it
        std::vector<std::pair<std::string, std::string>> g_declared;

        f64 ms_since(steady_t::time_point start)
        { return std::chrono::duration<f64, std::milli>(steady_t::now() - start).count(); }

        std::string entry_key(std::string_view path, std::string_view entry)
        {
            std::string key(path);
            key += '|';
            key += entry;
            return key;
        }

        std::string key_of(std::string_view path, std::string_view entry, u32 switches, std::string_view class_name)
        {
            std::string key = entry_key(path, entry);
            key += '|';
            key += std::to_string(switches);
            key += '|';
            key += class_name;
            return key;
        }

        std::string key_of(std::string_view path, const shader_kernel_header_t& h)
        { return key_of(path, h.entry, h.switches, h.class_name); }

        // what the pipeline is named in logs and debug tools
        std::string display_name(std::string_view path, const shader_kernel_header_t& h)
        {
            std::string name = std::string(path) + ":" + h.name;
            if (h.class_name[0] != '\0') { name += std::string("<") + h.class_name + ">"; }
            return name;
        }

        std::vector<std::string> split_names(std::string_view list)
        {
            std::vector<std::string> out;
            for (size_t at = 0; at < list.size();)
            {
                const size_t end = std::min(list.find(' ', at), list.size());
                if (end > at) { out.emplace_back(list.substr(at, end - at)); }
                at = end + 1;
            }
            return out;
        }

        VkShaderModule create_module(const std::vector<u32>& code)
        {
            if (code.empty()) { return VK_NULL_HANDLE; }

            VkShaderModuleCreateInfo info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize = code.size() * sizeof(u32);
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

            void create(const shader_kernel_t& k)
            {
                vert = create_module(k.vert);
                frag = create_module(k.frag);
                comp = create_module(k.comp);
            }

            void destroy()
            {
                for (VkShaderModule m : {vert, frag, comp})
                {
                    if (m != VK_NULL_HANDLE) { vkDestroyShaderModule(ctx.device, m, nullptr); }
                }
            }
        };

        // the fallbacks the device needs (SHADER_TIER_*)
        u32 device_tier()
        {
            return (ctx.caps.ray_query ? 0u : SHADER_TIER_SOFTWARE_RAYS) |
                   (ctx.caps.mesh_shader ? 0u : SHADER_TIER_VERTEX_RASTER);
        }

        // the kernel its entry, switches and class take on this device
        bool on_device(const shader_kernel_header_t& h) { return ((h.tiers >> device_tier()) & 1u) != 0; }

        // capabilities lead a module: the first the device was created without, nullptr: none
        const char* unsupported(const shader_kernel_t& k)
        {
            constexpr u32 OP_CAPABILITY = 17;
            for (const std::vector<u32>* code : {&k.vert, &k.frag, &k.comp})
            {
                for (size_t i = 5; i + 1 < code->size();)
                {
                    const u32 count = (*code)[i] >> 16;
                    if (count == 0 || ((*code)[i] & 0xffffu) != OP_CAPABILITY) { break; }
                    if (const char* missing = device::unsupported_capability((*code)[i + 1])) { return missing; }
                    i += count;
                }
            }
            return nullptr;
        }

        VkCullModeFlags cull_flags(cull_mode_e cull)
        {
            switch (cull)
            {
            case cull_mode_e::BACK: return VK_CULL_MODE_BACK_BIT;
            case cull_mode_e::FRONT: return VK_CULL_MODE_FRONT_BIT;
            case cull_mode_e::NONE:
            case cull_mode_e::DYNAMIC: break;
            }
            return VK_CULL_MODE_NONE;
        }

        VkBlendFactor src_factor(blend_mode_e blend, bool alpha)
        {
            switch (blend)
            {
            case blend_mode_e::TRANSPARENT_ALPHA: return alpha ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA;
            case blend_mode_e::TRANSPARENT_ADD: return VK_BLEND_FACTOR_ONE;
            case blend_mode_e::TRANSPARENT_MULT: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
            case blend_mode_e::TRANSPARENT_DUAL:
            case blend_mode_e::TRANSPARENT_LAYER: return alpha ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
            case blend_mode_e::TRANSPARENT_PREMULTIPLIED: return VK_BLEND_FACTOR_ONE;
            case blend_mode_e::SOLID: break;
            }
            return VK_BLEND_FACTOR_ONE;
        }

        VkBlendFactor dst_factor(blend_mode_e blend, bool alpha)
        {
            switch (blend)
            {
            case blend_mode_e::TRANSPARENT_ALPHA:
            case blend_mode_e::TRANSPARENT_PREMULTIPLIED:
            case blend_mode_e::TRANSPARENT_LAYER: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case blend_mode_e::TRANSPARENT_ADD: return VK_BLEND_FACTOR_ONE;
            case blend_mode_e::TRANSPARENT_DUAL: return alpha ? VK_BLEND_FACTOR_SRC1_ALPHA : VK_BLEND_FACTOR_SRC1_COLOR;
            case blend_mode_e::TRANSPARENT_MULT:
            case blend_mode_e::SOLID: break;
            }
            return VK_BLEND_FACTOR_ZERO;
        }

        // translates the cooked description
        VkPipeline create_pipeline(const shader_kernel_header_t& d, const modules_t& m, const std::string& name)
        {
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkResult result = VK_ERROR_UNKNOWN;
            const steady_t::time_point start = steady_t::now();
            // statistics: compiled for real, the cache neither hit nor grown
            const VkPipelineCreateFlags flags =
                ctx.caps.shader_stats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : VkPipelineCreateFlags{0};
            const VkPipelineCache cache = ctx.caps.shader_stats ? VK_NULL_HANDLE : ctx.pipeline_cache;

            if (d.kind == kernel_kind_e::COMPUTE)
            {
                const VkComputePipelineCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .flags = flags,
                    .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                              .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                              .module = m.comp,
                              .pName = d.comp_name},
                    .layout = g_layout,
                };
                result = vkCreateComputePipelines(ctx.device, cache, 1, &info, nullptr, &pipeline);
            }
            else
            {
                VkPipelineShaderStageCreateInfo stages[2] = {
                    {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .stage = d.mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT,
                     .module = m.vert,
                     .pName = d.vert_name},
                    {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                     .module = m.frag,
                     .pName = d.frag_name},
                };
                const u32 stage_count = m.frag != VK_NULL_HANDLE ? 2u : 1u;
                if (m.vert == VK_NULL_HANDLE)
                {
                    TAU_LOG_ERROR("PIPELINES", "{} lacks its vertex code", name);
                    return VK_NULL_HANDLE;
                }

                VkFormat color_formats[PIPELINE_MAX_COLOR_TARGETS];
                for (u32 i = 0; i < d.color_count; i++)
                {
                    const VkFormat f = static_cast<VkFormat>(d.color_formats[i]);
                    const bool gamma =
                        f == TAU_FORMAT_SWAPCHAIN_GAMMA && ctx.surface_gamma_format != VK_FORMAT_UNDEFINED;
                    color_formats[i] = gamma ? ctx.surface_gamma_format
                                       : f == VK_FORMAT_UNDEFINED || f == TAU_FORMAT_SWAPCHAIN_GAMMA
                                           ? ctx.surface_format.format
                                           : f;
                }
                const VkPipelineRenderingCreateInfo rendering = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                    .colorAttachmentCount = d.color_count,
                    .pColorAttachmentFormats = d.color_count > 0 ? color_formats : nullptr,
                    .depthAttachmentFormat = !d.depth_attachment ? VK_FORMAT_UNDEFINED
                                             : d.depth_format != VK_FORMAT_UNDEFINED
                                                 ? static_cast<VkFormat>(d.depth_format)
                                                 : ctx.depth_format,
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
                    .depthClampEnable = d.depth_clamp ? VK_TRUE : VK_FALSE,
                    .polygonMode = VK_POLYGON_MODE_FILL,
                    .cullMode = cull_flags(d.cull),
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
                    .dstColorBlendFactor = dst_factor(d.blend, false),
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = src_factor(d.blend, true),
                    .dstAlphaBlendFactor = dst_factor(d.blend, true),
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                      VK_COLOR_COMPONENT_A_BIT,
                };
                VkPipelineColorBlendAttachmentState attachments[PIPELINE_MAX_COLOR_TARGETS];
                for (u32 i = 0; i < d.color_count; i++) { attachments[i] = attachment; }
                const VkPipelineColorBlendStateCreateInfo blend = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                    .attachmentCount = d.color_count,
                    .pAttachments = d.color_count > 0 ? attachments : nullptr,
                };

                const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                         VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE};
                const VkPipelineDynamicStateCreateInfo dynamic = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                    .dynamicStateCount = d.cull == cull_mode_e::DYNAMIC ? 4u : 2u,
                    .pDynamicStates = dynamic_states,
                };

                const VkGraphicsPipelineCreateInfo info = {
                    .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                    .pNext = &rendering,
                    .flags = flags,
                    .stageCount = stage_count,
                    .pStages = stages,
                    // a mesh shader assembles its own primitives
                    .pVertexInputState = d.mesh ? nullptr : &vertex_input,
                    .pInputAssemblyState = d.mesh ? nullptr : &input_assembly,
                    .pViewportState = &viewport,
                    .pRasterizationState = &raster,
                    .pMultisampleState = &multisample,
                    .pDepthStencilState = &depth,
                    .pColorBlendState = &blend,
                    .pDynamicState = &dynamic,
                    .layout = g_layout,
                };
                result = vkCreateGraphicsPipelines(ctx.device, cache, 1, &info, nullptr, &pipeline);
            }

            note_pipeline_created(ms_since(start));
            if (result != VK_SUCCESS)
            {
                TAU_LOG_ERROR("PIPELINES", "Failed to create the pipeline {}: {}", name, result_name(result));
                return VK_NULL_HANDLE;
            }
            device::name(pipeline, VK_OBJECT_TYPE_PIPELINE, name.c_str());
            return pipeline;
        }

        // g_mutex held; the slot's old pipeline retired
        u32 install(const std::string& key, const std::string& name, const shader_kernel_t& kernel, VkPipeline pipeline)
        {
            const auto it = g_by_key.find(key);
            u32 index = 0;
            if (it == g_by_key.end())
            {
                index = static_cast<u32>(g_slots.size());
                g_slots.emplace_back();
                g_by_key.emplace(key, index);
                // a family resolved before may have missed it
                g_version++;
            }
            else
            {
                index = it->second;
            }

            slot_t& slot = g_slots[index];
            if (slot.pipeline != VK_NULL_HANDLE) { deletion::retire(deletion::pipeline(slot.pipeline)); }
            slot.name = name;
            slot.content_hash = kernel.content_hash;
            slot.pipeline = pipeline;
            slot.bind_point = kernel.header.kind == kernel_kind_e::COMPUTE ? VK_PIPELINE_BIND_POINT_COMPUTE
                                                                           : VK_PIPELINE_BIND_POINT_GRAPHICS;
            return index;
        }

        // g_mutex held
        bool current(const std::string& key, u64 content_hash)
        {
            const auto it = g_by_key.find(key);
            return it != g_by_key.end() && g_slots[it->second].content_hash == content_hash;
        }

        u32 slot_of(const std::string& key)
        {
            const auto it = g_by_key.find(key);
            return it == g_by_key.end() ? 0 : it->second;
        }

        const std::vector<std::string>& class_names(const family_t& f)
        { return g_class_names[static_cast<size_t>(f.kind)]; }

        // slots per switch combination
        u32 classes_max(const family_t& f)
        {
            if (!f.classes) { return 1; }
            return f.kind == class_kind_e::PARTICLE ? TAU_PARTICLE_CLASS_MAX : TAU_MATERIAL_CLASS_MAX;
        }

        // g_mutex held: the caller's names against the entry's switches, then the slots by them
        // false: no kernel names the entry (yet)
        bool resolve(family_t& f)
        {
            f.version = g_version;
            f.matched = false;
            f.slots.clear();
            const auto it = g_entries.find(entry_key(f.path, f.entry));
            if (it == g_entries.end()) { return false; }
            const entry_info_t& info = it->second;
            f.classes = info.classes;

            u32 used = 0;
            bool same = f.names.size() == info.switches.size();
            for (size_t i = 0; same && i < f.names.size(); i++)
            {
                const auto at = std::find(info.switches.begin(), info.switches.end(), f.names[i]);
                const u32 bit = static_cast<u32>(at - info.switches.begin());
                same = at != info.switches.end() && !((used >> bit) & 1u);
                used |= 1u << bit;
                f.to_file[i] = static_cast<u8>(bit);
            }
            if (!same)
            {
                std::string asked;
                for (const std::string& name : f.names) { asked += (asked.empty() ? "" : " ") + name; }
                std::string has;
                for (const std::string& name : info.switches) { has += (has.empty() ? "" : " ") + name; }
                TAU_LOG_ERROR("PIPELINES", "{} entry '{}' has the switches '{}', its caller names '{}'", f.path,
                              f.entry, has, asked);
                return true;
            }

            f.matched = true;
            const u32 combinations = 1u << f.names.size();
            const u32 per = classes_max(f);
            f.slots.assign(static_cast<size_t>(combinations) * per, 0);
            for (u32 bits = 0; bits < combinations; bits++)
            {
                u32 file_bits = 0;
                for (size_t i = 0; i < f.names.size(); i++) { file_bits |= ((bits >> i) & 1u) << f.to_file[i]; }
                if (!f.classes)
                {
                    f.slots[bits] = slot_of(key_of(f.path, f.entry, file_bits, {}));
                    continue;
                }
                const std::vector<std::string>& names = class_names(f);
                for (size_t c = 0; c < names.size() && c < per; c++)
                {
                    f.slots[bits * per + c] = slot_of(key_of(f.path, f.entry, file_bits, names[c]));
                }
            }
            return true;
        }

        // g_mutex held: every slot found (a class without kernels counts as missing)
        bool complete(const family_t& f)
        {
            if (!f.matched) { return true; }
            const u32 per = classes_max(f);
            const size_t used = f.classes ? std::min<size_t>(class_names(f).size(), per) : 1;
            for (size_t at = 0; at < f.slots.size(); at += per)
            {
                for (size_t c = 0; c < used; c++)
                {
                    if (f.slots[at + c] == 0) { return false; }
                }
            }
            return true;
        }

        pipeline_h pick(const family_t& f, u32 switches, u32 class_id)
        {
            const u32 per = classes_max(f);
            const u32 c = f.classes ? class_id : 0u;
            const size_t at = static_cast<size_t>(switches) * per + c;
            if (!f.matched || c >= per || at >= f.slots.size()) { return {}; }
            return {f.slots[at]};
        }

        struct pending_t
        {
            std::string key;
            std::string name;
            const shader_kernel_t* kernel = nullptr;
            modules_t modules;
            VkPipeline pipeline = VK_NULL_HANDLE;
            // needs what the device lacks: installed without a pipeline
            const char* unsupported = nullptr;
        };

        // marks them and logs how many per missing feature, each at debug
        void mark_unsupported(std::vector<pending_t>& pending, bool log)
        {
            std::vector<std::pair<const char*, u32>> counts;
            for (pending_t& p : pending)
            {
                p.unsupported = unsupported(*p.kernel);
                if (p.unsupported == nullptr || !log) { continue; }
                TAU_LOG_DEBUG("PIPELINES", "{} needs {}: not built", p.name, p.unsupported);
                auto it = std::ranges::find(counts, p.unsupported, &std::pair<const char*, u32>::first);
                if (it == counts.end()) { it = counts.insert(it, {p.unsupported, 0}); }
                it->second++;
            }
            for (const auto& [missing, count] : counts)
            {
                TAU_LOG_WARN("PIPELINES", "{} kernel(s) need {}, which the device was created without: not built",
                             count, missing);
            }
        }

        // an entry's switches as its file says, noted when its kernels install
        struct entry_note_t
        {
            std::string key;
            entry_info_t info;
        };

        // g_mutex held: the kernels of `file` that are new or changed, and its entries
        void collect(const std::string& path, const shader_file_t& file, std::vector<pending_t>& out,
                     std::vector<entry_note_t>& entries)
        {
            for (const shader_kernel_t& k : file.kernels)
            {
                entries.push_back({
                    .key = entry_key(path, k.header.entry),
                    .info = {.switches = split_names(k.header.switch_names),
                             .classes = k.header.class_name[0] != '\0'}
                });
                if (!on_device(k.header)) { continue; }

                std::string key = key_of(path, k.header);
                if (current(key, k.content_hash)) { continue; }
                pending_t& p = out.emplace_back();
                p.key = std::move(key);
                p.name = display_name(path, k.header);
                p.kernel = &k;
            }
        }

        // g_mutex held
        void note_entries(const std::vector<entry_note_t>& entries)
        {
            for (const entry_note_t& e : entries)
            {
                const auto [it, inserted] = g_entries.try_emplace(e.key, e.info);
                if (inserted) { g_version++; }
                else if (!(it->second == e.info))
                {
                    it->second = e.info;
                    g_version++;
                }
            }
        }

        // g_mutex held: the built pipelines into their slots
        u32 install_built(std::vector<pending_t>& pending)
        {
            u32 built = 0;
            for (pending_t& p : pending)
            {
                // another thread installed the same kernel meanwhile
                if (current(p.key, p.kernel->content_hash))
                {
                    if (p.pipeline != VK_NULL_HANDLE) { deletion::retire(deletion::pipeline(p.pipeline)); }
                    continue;
                }
                // a slot find() reserved has no hash yet
                const u32 slot = slot_of(p.key);
                const bool rebuilt = slot != 0 && g_slots[slot].content_hash != 0;
                install(p.key, p.name, *p.kernel, p.pipeline);
                built++;
                if (rebuilt) { TAU_LOG_INFO("PIPELINES", "Rebuilt the pipeline {}", p.name); }
            }
            return built;
        }

        // builds on job threads (cache and device are internally synced), installs under the lock
        u32 build(std::vector<pending_t>& pending, const std::vector<entry_note_t>& entries)
        {
            if (!pending.empty())
            {
                mark_unsupported(pending, true);
                for (pending_t& p : pending)
                {
                    if (!p.unsupported) { p.modules.create(*p.kernel); }
                }
                jobs::counter_t counter;
                pending_t* items = pending.data();
                jobs::dispatch(
                    static_cast<u32>(pending.size()), 1,
                    [items](u32 begin, u32 end)
                    {
                        for (u32 i = begin; i < end; i++)
                        {
                            if (items[i].unsupported) { continue; }
                            items[i].pipeline =
                                create_pipeline(items[i].kernel->header, items[i].modules, items[i].name);
                        }
                    },
                    &counter);
                jobs::wait(&counter);
                for (pending_t& p : pending) { p.modules.destroy(); }
            }

            std::scoped_lock lock(g_mutex);
            note_entries(entries);
            return install_built(pending);
        }

        // creates the pipelines on threads of its own, the frame's job workers stay free; stops early on `cancel`
        void create_detached(std::vector<pending_t>& items, const std::atomic<bool>& cancel, std::atomic<u32>* done)
        {
            mark_unsupported(items, false);
            std::atomic<size_t> next = 0;
            auto work = [&]()
            {
                for (size_t i = next++; i < items.size() && !cancel; i = next++)
                {
                    pending_t& p = items[i];
                    if (p.unsupported)
                    {
                        if (done) { (*done)++; }
                        continue;
                    }
                    p.modules.create(*p.kernel);
                    p.pipeline = create_pipeline(p.kernel->header, p.modules, p.name);
                    p.modules.destroy();
                    if (done) { (*done)++; }
                }
            };

            const u32 workers = std::max(1u, std::thread::hardware_concurrency() / 2);
            std::vector<std::thread> threads;
            for (u32 t = 1; t < workers && t < items.size(); t++) { threads.emplace_back(work); }
            work();
            for (std::thread& t : threads) { t.join(); }
        }

        // installs every new or changed kernel of one file
        void install_file(const std::string& path, const shader_file_t& file)
        {
            std::vector<pending_t> pending;
            std::vector<entry_note_t> entries;
            {
                std::scoped_lock lock(g_mutex);
                collect(path, file, pending, entries);
                if (!pending.empty() && g_frozen)
                {
                    g_late.fetch_add(static_cast<u32>(pending.size()), std::memory_order_relaxed);
                    TAU_LOG_WARN("PIPELINES", "Building {} pipeline(s) of {} after startup", pending.size(), path);
                }
            }
            build(pending, entries);
        }

        bool read_cooked(std::string_view shader_path, shader_file_t& out)
        {
            const std::string cooked = assets::cooked_path(get_type_id<shader_t>(), shader_path);
            return vfs::exists(cooked) && read_shader_file(cooked, out);
        }

        // creates and drops pipelines on its own threads, the frame's job workers stay free
        struct warm_t
        {
            std::thread thread;
            std::atomic<u32> done = 0;
            std::atomic<u32> total = 0;
            std::atomic<bool> running = false;
            std::atomic<bool> cancel = false;
        };

        warm_t g_warm;

        void warm_run(std::vector<std::filesystem::path> files)
        {
            struct parsed_t
            {
                std::string path;
                shader_file_t file;
            };
            std::vector<parsed_t> parsed;
            parsed.reserve(files.size());
            for (const std::filesystem::path& path : files)
            {
                std::ifstream in(path, std::ios::binary);
                const std::vector<u8> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                parsed_t p = {.path = path.generic_string()};
                if (!bytes.empty() && parse_shader_file(p.path, bytes, p.file)) { parsed.push_back(std::move(p)); }
            }

            std::vector<pending_t> kernels;
            for (const parsed_t& p : parsed)
            {
                for (const shader_kernel_t& k : p.file.kernels)
                {
                    if (on_device(k.header))
                    {
                        kernels.push_back({.name = display_name(p.path, k.header), .kernel = &k});
                    }
                }
            }
            g_warm.total = static_cast<u32>(kernels.size());

            create_detached(kernels, g_warm.cancel, &g_warm.done);
            for (const pending_t& k : kernels)
            {
                if (k.pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(ctx.device, k.pipeline, nullptr); }
            }
            g_warm.running = false;
        }

        // hot reload rebuilds: one worker takes the batches in order, update() installs them at a frame start
        struct batch_t
        {
            std::vector<std::string> paths;
            std::function<void()> on_install;
            // the worker's: read files, their new or changed kernels built
            std::vector<std::pair<std::string, std::unique_ptr<shader_file_t>>> files;
            std::vector<pending_t> pending;
            std::vector<entry_note_t> entries;
            f64 build_ms = 0.0;
        };

        struct refresh_t
        {
            std::thread thread;
            std::condition_variable wake;
            std::condition_variable idle;
            // under g_mutex
            std::deque<std::unique_ptr<batch_t>> queued;
            std::vector<std::unique_ptr<batch_t>> ready;
            bool building = false;
            bool stop = false;
            // a batch built across a cancel is dropped
            u64 generation = 0;
            // paths of queued, building and ready batches, by count: kernel() builds none of their kernels
            std::unordered_map<std::string, u32> paths;
            std::atomic<bool> cancel = false;
        };

        refresh_t g_refresh;

        void destroy_unused(std::vector<pending_t>& pending)
        {
            for (pending_t& p : pending)
            {
                if (p.pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(ctx.device, p.pipeline, nullptr); }
                p.pipeline = VK_NULL_HANDLE;
            }
        }

        void refresh_run()
        {
            std::unique_lock lock(g_mutex);
            while (true)
            {
                g_refresh.wake.wait(lock, [] { return g_refresh.stop || !g_refresh.queued.empty(); });
                if (g_refresh.stop) { return; }

                std::unique_ptr<batch_t> batch = std::move(g_refresh.queued.front());
                g_refresh.queued.pop_front();
                g_refresh.building = true;
                const u64 generation = g_refresh.generation;
                lock.unlock();

                const steady_t::time_point start = steady_t::now();
                for (const std::string& path : batch->paths)
                {
                    auto file = std::make_unique<shader_file_t>();
                    if (read_cooked(path, *file)) { batch->files.emplace_back(path, std::move(file)); }
                }
                lock.lock();
                for (const auto& [path, file] : batch->files) { collect(path, *file, batch->pending, batch->entries); }
                lock.unlock();

                create_detached(batch->pending, g_refresh.cancel, nullptr);
                batch->build_ms = ms_since(start);

                lock.lock();
                g_refresh.building = false;
                g_refresh.idle.notify_all();
                if (generation == g_refresh.generation)
                {
                    g_refresh.ready.push_back(std::move(batch));
                    continue;
                }
                lock.unlock();
                destroy_unused(batch->pending);
                lock.lock();
            }
        }

        // the queued, building and ready batches dropped; the worker stays
        void cancel_refreshes()
        {
            std::vector<std::unique_ptr<batch_t>> dropped;
            {
                std::unique_lock lock(g_mutex);
                g_refresh.generation++;
                g_refresh.cancel = true;
                for (std::unique_ptr<batch_t>& b : g_refresh.queued) { dropped.push_back(std::move(b)); }
                for (std::unique_ptr<batch_t>& b : g_refresh.ready) { dropped.push_back(std::move(b)); }
                g_refresh.queued.clear();
                g_refresh.ready.clear();
                g_refresh.paths.clear();
                g_refresh.idle.wait(lock, [] { return !g_refresh.building; });
                g_refresh.cancel = false;
            }
            for (std::unique_ptr<batch_t>& b : dropped) { destroy_unused(b->pending); }
        }

        // g_mutex held: handles asked for before the first build, now that it ran
        void check_declared()
        {
            for (const auto& [path, entry] : g_declared)
            {
                const auto info = g_entries.find(entry_key(path, entry));
                if (info == g_entries.end()) { TAU_LOG_ERROR("PIPELINES", "{} has no entry '{}'", path, entry); }
                else if (info->second.classes || !info->second.switches.empty())
                {
                    TAU_LOG_ERROR("PIPELINES", "{} entry '{}' has switches or a class parameter: find_family", path,
                                  entry);
                }
            }
            g_declared.clear();
            for (size_t i = 1; i < g_families.size(); i++)
            {
                family_t& f = g_families[i];
                if (!resolve(f)) { TAU_LOG_ERROR("PIPELINES", "{} has no entry '{}'", f.path, f.entry); }
            }
        }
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
    }

    void build_all()
    {
        cancel_refreshes();
        const steady_t::time_point start = steady_t::now();

        std::vector<std::unique_ptr<shader_file_t>> files;
        std::vector<pending_t> pending;
        std::vector<entry_note_t> entries;
        for (const auto& [path, guid] : assets::locations())
        {
            if (!assets::path_is<shader_t>(path)) { continue; }

            auto file = std::make_unique<shader_file_t>();
            if (!read_cooked(path, *file) || file->kernels.empty()) { continue; }
            std::scoped_lock lock(g_mutex);
            collect(path, *file, pending, entries);
            files.push_back(std::move(file));
        }

        const u32 built = build(pending, entries);
        {
            std::scoped_lock lock(g_mutex);
            if (!g_built) { check_declared(); }
            g_built = true;
        }
        if (built > 0) { TAU_LOG_INFO("PIPELINES", "Built {} pipelines in {:.1f} ms", built, ms_since(start)); }
    }

    void update()
    {
        std::vector<std::unique_ptr<batch_t>> ready;
        bool first = false;
        {
            std::scoped_lock lock(g_mutex);
            first = !g_built;
            ready.swap(g_refresh.ready);
        }
        if (first) { build_all(); }

        for (std::unique_ptr<batch_t>& batch : ready)
        {
            if (batch->on_install) { batch->on_install(); }

            std::scoped_lock lock(g_mutex);
            note_entries(batch->entries);
            const u32 built = install_built(batch->pending);
            for (const std::string& path : batch->paths)
            {
                const auto it = g_refresh.paths.find(path);
                if (it != g_refresh.paths.end() && --it->second == 0) { g_refresh.paths.erase(it); }
            }
            TAU_LOG_INFO("PIPELINES", "Refreshed {} pipeline(s) of {} file(s), built in {:.1f} ms", built,
                         batch->files.size(), batch->build_ms);
        }
    }

    pipeline_h acquire(std::string_view shader_path, const shader_file_t& file)
    {
        if (file.kernels.empty()) { return {}; }

        const std::string path(shader_path);
        install_file(path, file);

        const shader_kernel_t* first = nullptr;
        for (const shader_kernel_t& k : file.kernels)
        {
            if (!on_device(k.header)) { continue; }
            if (!first) { first = &k; }
            if (k.header.kind != kernel_kind_e::RASTER) { continue; }
            first = &k;
            break;
        }
        if (!first) { return {}; }
        std::scoped_lock lock(g_mutex);
        return {slot_of(key_of(path, first->header))};
    }

    pipeline_h find(std::string_view shader_path, std::string_view entry)
    {
        const std::string key = key_of(shader_path, entry, 0, {});
        {
            std::scoped_lock lock(g_mutex);
            if (const u32 slot = slot_of(key); slot != 0) { return {slot}; }
            if (!g_built)
            {
                const u32 index = static_cast<u32>(g_slots.size());
                g_slots.emplace_back();
                g_by_key.emplace(key, index);
                g_declared.emplace_back(shader_path, entry);
                return {index};
            }
        }

        shader_file_t file;
        if (!read_cooked(shader_path, file)) { return {}; }
        install_file(std::string(shader_path), file);

        std::scoped_lock lock(g_mutex);
        const auto info = g_entries.find(entry_key(shader_path, entry));
        if (info != g_entries.end() && (info->second.classes || !info->second.switches.empty()))
        {
            TAU_LOG_ERROR("PIPELINES", "{} entry '{}' has switches or a class parameter: find_family", shader_path,
                          entry);
            return {};
        }
        const u32 slot = slot_of(key);
        if (slot == 0) { TAU_LOG_ERROR("PIPELINES", "{} has no entry '{}'", shader_path, entry); }
        return {slot};
    }

    pipeline_h lookup(std::string_view shader_path, std::string_view entry)
    {
        const std::string key = key_of(shader_path, entry, 0, {});
        std::scoped_lock lock(g_mutex);
        return {slot_of(key)};
    }

    u64 version()
    {
        std::scoped_lock lock(g_mutex);
        return g_version;
    }

    family_h find_family(std::string_view shader_path, std::string_view entry,
                         std::initializer_list<std::string_view> switches)
    { return find_family(shader_path, entry, switches, class_kind_e::MATERIAL); }

    family_h find_family(std::string_view shader_path, std::string_view entry,
                         std::initializer_list<std::string_view> switches, class_kind_e kind)
    {
        std::string key = entry_key(shader_path, entry);
        for (std::string_view name : switches)
        {
            key += '|';
            key += name;
        }
        u32 index = 0;
        {
            std::scoped_lock lock(g_mutex);
            if (const auto it = g_family_by_key.find(key); it != g_family_by_key.end()) { return {it->second}; }
            if (switches.size() > SHADER_SWITCHES_MAX)
            {
                TAU_LOG_ERROR("PIPELINES", "{} entry '{}': {} switches, at most {}", shader_path, entry,
                              switches.size(), SHADER_SWITCHES_MAX);
                return {};
            }
            index = static_cast<u32>(g_families.size());
            family_t& f = g_families.emplace_back();
            f.path = std::string(shader_path);
            f.entry = std::string(entry);
            f.names.assign(switches.begin(), switches.end());
            f.kind = kind;
            g_family_by_key.emplace(std::move(key), index);
            // the names checked now, so a mismatch shows at init; before the first build by it
            if (resolve(f) || !g_built) { return {index}; }
        }

        shader_file_t file;
        if (!read_cooked(shader_path, file)) { return {index}; }
        install_file(std::string(shader_path), file);
        std::scoped_lock lock(g_mutex);
        if (!resolve(g_families[index])) { TAU_LOG_ERROR("PIPELINES", "{} has no entry '{}'", shader_path, entry); }
        return {index};
    }

    pipeline_h kernel(family_h h, u32 switches, u32 class_id)
    {
        std::string path;
        {
            std::scoped_lock lock(g_mutex);
            if (h.index == 0 || h.index >= g_families.size()) { return {}; }
            family_t& f = g_families[h.index];
            if (f.version == g_version || (resolve(f) && complete(f))) { return pick(f, switches, class_id); }
            // no build yet, or a refresh of the file on its way: none of its kernels built here
            if (!g_built || g_refresh.paths.contains(f.path)) { return pick(f, switches, class_id); }
            path = f.path;
        }

        // first use: the file's kernels were not built yet
        shader_file_t file;
        if (read_cooked(path, file)) { install_file(path, file); }
        std::scoped_lock lock(g_mutex);
        family_t& f = g_families[h.index];
        if (!resolve(f)) { TAU_LOG_ERROR("PIPELINES", "{} has no entry '{}'", f.path, f.entry); }
        return pick(f, switches, class_id);
    }

    void set_class_names(class_kind_e kind, std::span<const std::string> names)
    {
        std::scoped_lock lock(g_mutex);
        g_class_names[static_cast<size_t>(kind)].assign(names.begin(), names.end());
        g_version++;
    }

    void refresh(std::vector<std::string> shader_paths, std::function<void()> on_install)
    {
        if (shader_paths.empty() && !on_install) { return; }

        auto batch = std::make_unique<batch_t>();
        batch->paths = std::move(shader_paths);
        batch->on_install = std::move(on_install);

        std::scoped_lock lock(g_mutex);
        for (const std::string& path : batch->paths) { g_refresh.paths[path]++; }
        g_refresh.queued.push_back(std::move(batch));
        if (!g_refresh.thread.joinable()) { g_refresh.thread = std::thread(&refresh_run); }
        g_refresh.wake.notify_one();
    }

    u32 refreshing()
    {
        std::scoped_lock lock(g_mutex);
        return static_cast<u32>(g_refresh.queued.size() + g_refresh.ready.size()) + (g_refresh.building ? 1u : 0u);
    }

    VkPipeline get(pipeline_h h)
    {
        std::scoped_lock lock(g_mutex);
        return h.index < g_slots.size() ? g_slots[h.index].pipeline : VK_NULL_HANDLE;
    }

    VkPipelineLayout layout() { return g_layout; }

    bool bind(VkCommandBuffer cmd, pipeline_h h, u32 view_offset)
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

    bool bind(const graph::record_ctx_t& rc, pipeline_h h, u32 view_offset)
    {
        if (bind(rc.cmd, h, view_offset)) { return true; }
        rc.failed = true;
        return false;
    }

    void push(VkCommandBuffer cmd, const gpu::PushConstants& pc)
    { vkCmdPushConstants(cmd, g_layout, VK_SHADER_STAGE_ALL, 0, sizeof(gpu::PushConstants), &pc); }

    void set_raster(VkCommandBuffer cmd, raster_mode_e mode)
    {
        switch (mode)
        {
        case raster_mode_e::CULL_CCW:
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
            return;
        case raster_mode_e::CULL_CW:
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);
            return;
        case raster_mode_e::TWO_SIDED:
            vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
            return;
        }
    }

    void draw_groups(VkCommandBuffer cmd, u32 x, u32 y)
    {
        if (ctx.caps.mesh_shader) { vkCmdDrawMeshTasksEXT(cmd, x, y, 1); }
        else
        {
            vkCmdDraw(cmd, x * TAU_MESHLET_SLOT_VERTICES, y, 0, 0);
        }
    }

    u32 max_groups()
    { return ctx.caps.mesh_shader ? std::max(ctx.caps.max_mesh_groups, 1u) : ~0u / TAU_MESHLET_SLOT_VERTICES; }

    void warm_start(std::vector<std::filesystem::path> cooked_files)
    {
        warm_cancel(true);
        g_warm.done = 0;
        g_warm.total = 0;
        g_warm.cancel = false;
        g_warm.running = true;
        g_warm.thread = std::thread(&warm_run, std::move(cooked_files));
    }

    warm_progress_t warm_progress() { return {g_warm.done, g_warm.total, g_warm.running}; }

    void warm_cancel(bool wait)
    {
        g_warm.cancel = true;
        if (wait && g_warm.thread.joinable()) { g_warm.thread.join(); }
    }

    void freeze()
    {
        bool first = false;
        {
            std::scoped_lock lock(g_mutex);
            first = !g_built;
        }
        if (first) { build_all(); }

        std::scoped_lock lock(g_mutex);
        g_frozen = true;
    }

    u32 late_count() { return g_late.load(std::memory_order_relaxed); }

    std::vector<named_t> list()
    {
        std::scoped_lock lock(g_mutex);
        std::vector<named_t> out;
        for (const slot_t& slot : g_slots)
        {
            if (slot.pipeline != VK_NULL_HANDLE) { out.push_back({slot.name, slot.pipeline}); }
        }
        return out;
    }

    void shutdown()
    {
        warm_cancel(true);
        cancel_refreshes();
        {
            std::scoped_lock lock(g_mutex);
            g_refresh.stop = true;
            g_refresh.wake.notify_all();
        }
        if (g_refresh.thread.joinable()) { g_refresh.thread.join(); }

        std::scoped_lock lock(g_mutex);
        g_refresh.stop = false;
        g_built = false;
        g_declared.clear();
        for (const slot_t& slot : g_slots)
        {
            if (slot.pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(ctx.device, slot.pipeline, nullptr); }
        }
        g_slots.assign(1, {});
        g_by_key.clear();
        g_families.assign(1, {});
        g_family_by_key.clear();
        g_entries.clear();
        g_version++;
        if (g_layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(ctx.device, g_layout, nullptr); }
        g_layout = VK_NULL_HANDLE;
        g_frozen = false;
        g_late = 0;
    }
} // namespace tau::renderer::pipelines
