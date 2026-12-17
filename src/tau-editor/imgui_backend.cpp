#include "imgui_backend.h"

#include "imgui/imgui.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/static_image.h"
#include "tau/rhi/submit.h"
#include "tau/rhi/swapchain.h"
#include "tau/rhi/vulkan.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace tau::editor::imgui
{
    namespace
    {
        // imgui.slang's ImGuiShader
        struct material_gpu_t
        {
            vec2 scale;
            vec2 translate;
            VkDeviceAddress vertex_buffer;
            // the target is the swapchain's UNORM view: blending in sRGB space
            u32 gamma_target;
        };

        struct host_buffer_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            void* mapped = nullptr;
            size_t size = 0;
            // device-address buffers only
            VkDeviceAddress address = 0;
        };

        // one draw's geometry and shader parameters: a frame slot's, of either window kind
        struct draw_buffers_t
        {
            host_buffer_t vertices;
            host_buffer_t indices;
            host_buffer_t material;
        };

        // a platform window's frame in flight
        struct window_slot_t
        {
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            // the upload acquires taken at submit
            VkCommandBuffer prologue = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;
            VkSemaphore image_available = VK_NULL_HANDLE;
            draw_buffers_t buffers;
        };

        // a panel dragged out of the main window
        struct window_t
        {
            renderer::swapchain::swapchain_t swapchain;
            window_slot_t slots[renderer::MAX_FRAMES_IN_FLIGHT];
            u32 slot = 0;
            u32 image = 0;
            // rendered this tick, presented by swap_buffers
            bool acquired = false;
        };

        renderer::pipelines::pipeline_h g_pipeline;
        // the main window's, per frame slot
        draw_buffers_t g_main[renderer::MAX_FRAMES_IN_FLIGHT];
        ImDrawData* g_draw_data = nullptr;

        // the editor's own allocations' memory category
        constexpr const char* EDITOR_MEMORY = "Editor";

        constexpr VkBufferUsageFlags ADDRESSED =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

        void release(host_buffer_t& b)
        {
            if (b.buffer != VK_NULL_HANDLE) { renderer::device::destroy_buffer(b.buffer, b.allocation); }
            b = {};
        }

        void release(draw_buffers_t& b)
        {
            release(b.vertices);
            release(b.indices);
            release(b.material);
        }

        // the slot's previous use finished (its fence / the frame's wait): replaced right away
        void grow(host_buffer_t& b, size_t needed, VkBufferUsageFlags usage)
        {
            needed = std::max<size_t>(needed, 4);
            if (b.buffer != VK_NULL_HANDLE && b.size >= needed) { return; }
            release(b);

            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = needed + 5000,
                .usage = usage,
            };
            const VmaAllocationCreateInfo alloc_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };
            VmaAllocationInfo allocated;
            VK_CHECK(renderer::device::create_buffer(info, alloc_info, {EDITOR_MEMORY, "imgui"}, b.buffer, b.allocation,
                                                     &allocated));
            b.mapped = allocated.pMappedData;
            b.size = info.size;
            if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
            {
                b.address = renderer::get_buffer_address(b.buffer);
            }
        }

        // u32 indices that already point at their vertex: the shader pulls by vertex id, which leaves out vertexOffset
        // a list past 64k vertices splits into commands with their own VtxOffset
        void upload_geometry(const ImDrawData* draw_data, ImDrawVert* vtx_dst, u32* idx_dst)
        {
            u32 list_base = 0;
            for (const ImDrawList* cmd_list : draw_data->CmdLists)
            {
                std::memcpy(vtx_dst, cmd_list->VtxBuffer.Data, cmd_list->VtxBuffer.Size * sizeof(ImDrawVert));
                for (const ImDrawCmd& cmd : cmd_list->CmdBuffer)
                {
                    const u32 base = list_base + cmd.VtxOffset;
                    for (u32 j = cmd.IdxOffset; j < cmd.IdxOffset + cmd.ElemCount; j++)
                    {
                        idx_dst[j] = static_cast<u32>(cmd_list->IdxBuffer.Data[j]) + base;
                    }
                }
                vtx_dst += cmd_list->VtxBuffer.Size;
                idx_dst += cmd_list->IdxBuffer.Size;
                list_base += static_cast<u32>(cmd_list->VtxBuffer.Size);
            }
        }

        void upload(const ImDrawData* draw_data, draw_buffers_t& b)
        {
            grow(b.vertices, draw_data->TotalVtxCount * sizeof(ImDrawVert), ADDRESSED);
            grow(b.indices, draw_data->TotalIdxCount * sizeof(u32), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            grow(b.material, sizeof(material_gpu_t), ADDRESSED);

            upload_geometry(draw_data, static_cast<ImDrawVert*>(b.vertices.mapped),
                            static_cast<u32*>(b.indices.mapped));

            const vec2 scale = {2.0f / draw_data->DisplaySize.x, 2.0f / draw_data->DisplaySize.y};
            const material_gpu_t material = {
                .scale = scale,
                .translate = {-1.0f - draw_data->DisplayPos.x * scale.x, -1.0f - draw_data->DisplayPos.y * scale.y},
                .vertex_buffer = b.vertices.address,
                .gamma_target = renderer::ctx.surface_gamma_format != VK_FORMAT_UNDEFINED ? 1u : 0u,
            };
            std::memcpy(b.material.mapped, &material, sizeof(material));
        }

        // inside a rendering instance on a target of `extent`, after upload()
        void record(VkCommandBuffer cmd, const ImDrawData* draw_data, VkExtent2D extent, const draw_buffers_t& b)
        {
            if (!renderer::pipelines::bind(cmd, g_pipeline, renderer::frame::view_globals_offset(0))) { return; }
            vkCmdBindIndexBuffer(cmd, b.indices.buffer, 0, VK_INDEX_TYPE_UINT32);

            const ImVec2 fb_scale = draw_data->FramebufferScale;
            const f32 fb_width = draw_data->DisplaySize.x * fb_scale.x;
            const f32 fb_height = draw_data->DisplaySize.y * fb_scale.y;
            const VkViewport viewport = {0.0f, 0.0f, fb_width, fb_height, 0.0f, 1.0f};
            vkCmdSetViewport(cmd, 0, 1, &viewport);

            // the target can lag the window by a frame while it resizes
            const f32 max_x = std::min(fb_width, static_cast<f32>(extent.width));
            const f32 max_y = std::min(fb_height, static_cast<f32>(extent.height));

            gpu::PushConstants pc = {.material_buffer = b.material.address, .custom_data = 0};
            const ImVec2 clip_off = draw_data->DisplayPos;
            u32 index_base = 0;
            for (const ImDrawList* cmd_list : draw_data->CmdLists)
            {
                for (const ImDrawCmd& c : cmd_list->CmdBuffer)
                {
                    const f32 x0 = std::max(0.0f, (c.ClipRect.x - clip_off.x) * fb_scale.x);
                    const f32 y0 = std::max(0.0f, (c.ClipRect.y - clip_off.y) * fb_scale.y);
                    const f32 x1 = std::min(max_x, (c.ClipRect.z - clip_off.x) * fb_scale.x);
                    const f32 y1 = std::min(max_y, (c.ClipRect.w - clip_off.y) * fb_scale.y);
                    if (x1 <= x0 || y1 <= y0) { continue; }

                    const VkRect2D scissor = {
                        {static_cast<i32>(x0),      static_cast<i32>(y0)     },
                        {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}
                    };
                    vkCmdSetScissor(cmd, 0, 1, &scissor);

                    pc.texture_id = static_cast<u32>(c.GetTexID());
                    renderer::pipelines::push(cmd, pc);
                    vkCmdDrawIndexed(cmd, c.ElemCount, 1, c.IdxOffset + index_base, 0, 0);
                }
                index_base += static_cast<u32>(cmd_list->IdxBuffer.Size);
            }
        }

        // the whole texture from ImGui's CPU copy, also for an update: the atlas changes rarely, and a new image needs
        // no sync with the frames still sampling the old one (retired after them)
        void upload_texture(ImTextureData* tex)
        {
            IM_ASSERT(tex->Format == ImTextureFormat_RGBA32);
            renderer::static_image::image_t next = renderer::static_image::create(
                {
                    .name = "ImGui texture",
                    .category = EDITOR_MEMORY,
                    .group = "imgui",
                    // sRGB texels (the logo; the fonts' white and coverage read the same): sampled linear, as
                    // imgui.slang expects of every texture
                    .format = VK_FORMAT_R8G8B8A8_SRGB,
                    .extent = {static_cast<u32>(tex->Width), static_cast<u32>(tex->Height), 1}
            },
                {static_cast<const u8*>(tex->GetPixels()), static_cast<size_t>(tex->GetSizeInBytes())});
            if (!next.valid())
            {
                TAU_LOG_FATAL("IMGUI", "No memory for a {}x{} texture", tex->Width, tex->Height);
                abort();
            }

            auto* image = static_cast<renderer::static_image::image_t*>(tex->BackendUserData);
            if (image == nullptr)
            {
                image = IM_NEW(renderer::static_image::image_t)();
                tex->BackendUserData = image;
            }
            else
            {
                renderer::static_image::destroy(*image);
            }
            *image = next;

            tex->SetTexID(static_cast<ImTextureID>(image->id()));
            tex->SetStatus(ImTextureStatus_OK);
        }

        void destroy_texture(ImTextureData* tex)
        {
            auto* image = static_cast<renderer::static_image::image_t*>(tex->BackendUserData);
            if (image != nullptr)
            {
                renderer::static_image::destroy(*image);
                IM_DELETE(image);
            }
            tex->BackendUserData = nullptr;
            tex->SetTexID(ImTextureID_Invalid);
            tex->SetStatus(ImTextureStatus_Destroyed);
        }

        void update_textures(const ImDrawData* draw_data)
        {
            if (draw_data == nullptr || draw_data->Textures == nullptr) { return; }
            for (ImTextureData* tex : *draw_data->Textures)
            {
                switch (tex->Status)
                {
                case ImTextureStatus_WantCreate:
                case ImTextureStatus_WantUpdates: upload_texture(tex); break;
                case ImTextureStatus_WantDestroy: destroy_texture(tex); break;
                default: break;
                }
            }
        }

        void create_window(ImGuiViewport* viewport)
        {
            window_t* w = IM_NEW(window_t)();
            viewport->RendererUserData = w;

            const ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (pio.Platform_CreateVkSurface)
            {
                pio.Platform_CreateVkSurface(viewport, reinterpret_cast<ImU64>(renderer::ctx.instance), nullptr,
                                             reinterpret_cast<ImU64*>(&surface));
            }
            if (surface != VK_NULL_HANDLE && !renderer::swapchain::supports(surface, renderer::ctx.surface_format))
            {
                TAU_LOG_ERROR("IMGUI", "A platform window's surface lacks the main window's format {}",
                              static_cast<i32>(renderer::ctx.surface_format.format));
            }
            // never waits for a vblank: the main window paces the editor
            w->swapchain = {.surface = surface, .present = renderer::swapchain::present_e::LATEST, .rebuild = true};

            for (window_slot_t& slot : w->slots)
            {
                const VkCommandPoolCreateInfo pool_info = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                    .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                    .queueFamilyIndex = renderer::ctx.queue_fam_indices.graphics_family.value(),
                };
                VK_CHECK(vkCreateCommandPool(renderer::ctx.device, &pool_info, nullptr, &slot.pool));

                const VkCommandBufferAllocateInfo cmd_info = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    .commandPool = slot.pool,
                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    .commandBufferCount = 2,
                };
                VkCommandBuffer cmds[2];
                VK_CHECK(vkAllocateCommandBuffers(renderer::ctx.device, &cmd_info, cmds));
                slot.cmd = cmds[0];
                slot.prologue = cmds[1];

                const VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                                                      .flags = VK_FENCE_CREATE_SIGNALED_BIT};
                VK_CHECK(vkCreateFence(renderer::ctx.device, &fence_info, nullptr, &slot.fence));

                const VkSemaphoreCreateInfo sem_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                VK_CHECK(vkCreateSemaphore(renderer::ctx.device, &sem_info, nullptr, &slot.image_available));
            }
        }

        // before the platform backend destroys the native window: the swapchain right away
        void destroy_window(ImGuiViewport* viewport)
        {
            auto* w = static_cast<window_t*>(viewport->RendererUserData);
            if (w == nullptr) { return; }

            renderer::swapchain::destroy(w->swapchain);
            for (window_slot_t& slot : w->slots)
            {
                vkWaitForFences(renderer::ctx.device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
                release(slot.buffers);
                vkDestroySemaphore(renderer::ctx.device, slot.image_available, nullptr);
                vkDestroyFence(renderer::ctx.device, slot.fence, nullptr);
                vkDestroyCommandPool(renderer::ctx.device, slot.pool, nullptr);
            }
            if (w->swapchain.surface != VK_NULL_HANDLE)
            {
                vkDestroySurfaceKHR(renderer::ctx.instance, w->swapchain.surface, nullptr);
            }

            IM_DELETE(w);
            viewport->RendererUserData = nullptr;
        }

        void set_window_size(ImGuiViewport* viewport, ImVec2)
        {
            auto* w = static_cast<window_t*>(viewport->RendererUserData);
            if (w != nullptr) { w->swapchain.rebuild = true; }
        }

        void record_window(VkCommandBuffer cmd, const window_t& w, const ImDrawData* draw_data,
                           const draw_buffers_t& buffers)
        {
            const VkCommandBufferBeginInfo begin_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            vkBeginCommandBuffer(cmd, &begin_info);

            VkImageMemoryBarrier barrier = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = w.swapchain.images[w.image],
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            // from the acquire semaphore's wait stage: the transition waits for the presentation engine's read
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

            const VkRenderingAttachmentInfo color = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView =
                    w.swapchain.gamma_views.empty() ? w.swapchain.views[w.image] : w.swapchain.gamma_views[w.image],
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
            };
            const VkRenderingInfo rendering = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = {{0, 0}, w.swapchain.extent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &color,
            };
            vkCmdBeginRendering(cmd, &rendering);
            record(cmd, draw_data, w.swapchain.extent, buffers);
            vkCmdEndRendering(cmd);

            barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstAccessMask = 0;
            barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

            vkEndCommandBuffer(cmd);
        }

        void render_window(ImGuiViewport* viewport, void*)
        {
            auto* w = static_cast<window_t*>(viewport->RendererUserData);
            if (w == nullptr) { return; }
            w->acquired = false;

            // every early out before the acquire: an acquired image is always submitted and presented
            const ImDrawData* draw_data = viewport->DrawData;
            if (!draw_data || draw_data->DisplaySize.x <= 0.0f || draw_data->DisplaySize.y <= 0.0f) { return; }
            if (renderer::pipelines::get(g_pipeline) == VK_NULL_HANDLE) { return; }
            if (w->swapchain.handle == VK_NULL_HANDLE || w->swapchain.rebuild)
            {
                const VkExtent2D size = {static_cast<u32>(viewport->Size.x * viewport->FramebufferScale.x),
                                         static_cast<u32>(viewport->Size.y * viewport->FramebufferScale.y)};
                if (!renderer::swapchain::build(w->swapchain, size)) { return; }
            }

            window_slot_t& slot = w->slots[w->slot];
            vkWaitForFences(renderer::ctx.device, 1, &slot.fence, VK_TRUE, UINT64_MAX);

            // SUBOPTIMAL acquired the image: render and present it, rebuild after
            const VkResult res = renderer::swapchain::acquire(w->swapchain, slot.image_available, &w->image);
            if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) { return; }

            vkResetFences(renderer::ctx.device, 1, &slot.fence);
            vkResetCommandPool(renderer::ctx.device, slot.pool, 0);

            upload(draw_data, slot.buffers);
            record_window(slot.cmd, *w, draw_data, slot.buffers);

            renderer::submit::graphics({
                .cmd = slot.cmd,
                .prologue = slot.prologue,
                .wait = slot.image_available,
                .wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .signal = w->swapchain.release_semaphores[w->image],
                .fence = slot.fence,
            });
            w->acquired = true;
        }

        void swap_buffers(ImGuiViewport* viewport, void*)
        {
            auto* w = static_cast<window_t*>(viewport->RendererUserData);
            if (w == nullptr || !w->acquired) { return; }
            w->acquired = false;

            renderer::swapchain::present(w->swapchain, w->image);
            w->slot = (w->slot + 1) % renderer::MAX_FRAMES_IN_FLIGHT;
        }

        void record_main(const renderer::graph::record_ctx_t& rc, const void*)
        {
            const ImDrawData* draw_data = g_draw_data;
            if (!draw_data || draw_data->CmdListsCount == 0) { return; }
            if (draw_data->DisplaySize.x <= 0.0f || draw_data->DisplaySize.y <= 0.0f) { return; }

            draw_buffers_t& buffers = g_main[renderer::ctx.cur_frame];
            upload(draw_data, buffers);
            record(rc.cmd, draw_data, rc.area.extent, buffers);
        }

        // the views' output targets are sampled by the UI; the swapchain kept when a view drew it, else cleared
        void build_ui(renderer::graph::graph_t& g, const renderer::frame::frame_targets_t& f, ecs::registry_t&)
        {
            if (!f.swapchain.valid()) { return; }
            // ImGui's colours blend in sRGB space: the swapchain's UNORM view where there is one
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "ImGuiPass", &record_main, nullptr, 0, renderer::graph::PASS_ALIAS_VIEWS);
            for (const renderer::graph::image_h output : f.outputs)
            {
                renderer::graph::use(g, pass, output, renderer::graph::access_e::SAMPLED, renderer::graph::load_e::LOAD,
                                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            }
            if (f.swapchain_drawn)
            {
                renderer::graph::use(g, pass, f.swapchain, renderer::graph::access_e::COLOR_READ_WRITE);
            }
            else
            {
                renderer::graph::use(g, pass, f.swapchain, renderer::graph::access_e::COLOR_WRITE,
                                     renderer::graph::load_e::CLEAR);
            }
        }
    } // namespace

    void init()
    {
        ImGuiIO& io = ImGui::GetIO();
        // vertex offsets: see upload_geometry
        io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures |
                           ImGuiBackendFlags_RendererHasViewports;

        ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
        pio.Renderer_TextureMaxWidth = pio.Renderer_TextureMaxHeight =
            static_cast<i32>(renderer::ctx.properties.limits.maxImageDimension2D);
        pio.Renderer_CreateWindow = create_window;
        pio.Renderer_DestroyWindow = destroy_window;
        pio.Renderer_SetWindowSize = set_window_size;
        pio.Renderer_RenderWindow = render_window;
        pio.Renderer_SwapBuffers = swap_buffers;

        g_pipeline = renderer::pipelines::find("engine://assets/shaders/imgui.slang", "fs_imgui");
        renderer::frame::register_frame_producer("ImGui", renderer::FEATURE_ORDER_UI, &build_ui);
    }

    void shutdown()
    {
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures)
        {
            if (tex->RefCount == 1) { destroy_texture(tex); }
        }
        for (draw_buffers_t& b : g_main) { release(b); }
        g_pipeline = {};
    }

    void submit(ImDrawData* draw_data)
    {
        // before the main window and the platform windows record
        update_textures(draw_data);
        g_draw_data = draw_data;
    }
} // namespace tau::editor::imgui
