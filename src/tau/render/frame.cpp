#include "frame.h"

#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/texture.h"
#include "tau/components/camera.h"
#include "tau/components/transform.h"
#include "tau/containers/flat_map.h"
#include "tau/cpu_timers.h"
#include "tau/ecs.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/memory/arena_function.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/profiling.h"
#include "tau/render/decals.h"
#include "tau/render/dir_light_shadow_filter.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_occlusion.h"
#include "tau/render/gi_screen.h"
#include "tau/render/history.h"
#include "tau/render/hiz.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/lighting.h"
#include "tau/render/materials.h"
#include "tau/render/measure.h"
#include "tau/render/noise.h"
#include "tau/render/outline.h"
#include "tau/render/overlay.h"
#include "tau/render/path_trace.h"
#include "tau/render/post.h"
#include "tau/render/post/aa.h"
#include "tau/render/post/exposure.h"
#include "tau/render/post/profile_blend.h"
#include "tau/render/post/smaa.h"
#include "tau/render/post/taa.h"
#include "tau/render/ray_view.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/reflections.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/skinning.h"
#include "tau/render/sky.h"
#include "tau/render/table.h"
#include "tau/render/transparency.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/renderdoc.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/submit.h"
#include "tau/rhi/swapchain.h"
#include "tau/systems/camera.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <vector>

#ifdef TAU_ENABLE_PROFILING
    #include <tracy/TracyVulkan.hpp>
#endif

namespace tau::renderer::frame
{
    namespace
    {
        struct producer_t
        {
            u32_t name_hash;
            i32 order;
            producer_fn_t fn;
        };

        std::vector<producer_t> g_producers;
        graph::graph_cache_t* g_cache = nullptr;
        // the world's GPU updates (tables, skinning, acceleration structures), compiled and executed before the view
        // graph, so a view that fails leaves them done and the view reads them as committed
        graph::graph_t g_world_graph;
        graph::graph_t g_graph;
        bool g_failed_reported = false;
        // the output before anything is drawn, and a frame that did not compile
        constexpr VkClearValue OUTPUT_CLEAR = {.color = {{0.01f, 0.01f, 0.01f, 1.0f}}};
        flat_map_t<u32_t> g_output_texture_ids;

        // render() swaps buffers with the submit side, a moved from vector keeps no capacity
        struct pending_view_t
        {
            u32_t name_hash = 0;
            view_desc_t desc;
            u64_t camera_key = 0;
        };
        std::vector<pending_view_t> submitted_views;
        std::vector<pending_view_t> pending_views;
        std::vector<render_view_t> frame_views;
        std::vector<output_target_t> submitted_outputs;
        std::vector<output_target_t> frame_outputs;
        flat_map_t<debug_view_e> view_debug_views;
        // per view name: what its globals had last frame
        struct prev_view_t
        {
            mat4 view_proj;
            vec2 jitter;
        };
        flat_map_t<prev_view_t> g_prev_views;
        // per view name: last frame's SceneColor held the lit image (a debug view draws over it)
        flat_map_t<bool> g_scene_lit;
        bool g_debug_view_ignored_reported = false;
        flat_map_t<bool> view_post_processing;

        VkExtent2D g_render_extent = {0, 0};
        VkExtent2D g_logical_extent = {0, 0};

        bool image_acquired = false;
        u32_t acquired_index = 0;
        // a window resize, vsync change or SUBOPTIMAL / OUT_OF_DATE: rebuilt once no image is held
        bool g_rebuild = false;
        bool g_acquire_failed_reported = false;

        // per view globals: MAX_VIEWS_PER_FRAME slots per frame in flight
        u32_t g_globals_stride = 0;
        // frames rendered, for the views' history
        u64_t g_frame_number = 0;
        u32_t g_noise_frame = 0;
        // measure's seed: the screen noise offset in time
        u32_t noise_offset() { return measure::get().noise_seed * 1031u; }
        f32 g_dt_smooth = 0.0f;
        VkBuffer g_globals_buffer = VK_NULL_HANDLE;
        VmaAllocation g_globals_alloc = VK_NULL_HANDLE;
        u8* g_globals_mapped = nullptr;
        flat_map_t<u32_t> g_view_offsets[MAX_FRAMES_IN_FLIGHT];
        // jittered views' unjittered copies (find_overlay_globals_offset): slots after the views'
        flat_map_t<u32_t> g_overlay_offsets[MAX_FRAMES_IN_FLIGHT];
        mat4 g_pre_rotation = {};

        fallbacks_t g_fallbacks;

        struct inputs_t
        {
            // swapchain image, or the output target named by hash
            VkImage swapchain = VK_NULL_HANDLE;
            VkImageView swapchain_view = VK_NULL_HANDLE;
            bool to_swapchain = false;
            u32_t output_hash = 0;
            VkExtent2D output_extent = {};

            u32_t post_view_hash = 0;
            vec3 post_view_pos = {};
            bool post_enabled = true;
        };

#ifdef TAU_ENABLE_PROFILING
        TracyVkCtx tracy_vk_ctx = nullptr;
#endif

        // the extents follow a new swapchain; an output target overrides them until the next one
        void resize_swapchain()
        {
            g_rebuild = false;
            if (!swapchain::resize()) { return; }
            g_render_extent = swapchain::state().extent;
            g_logical_extent = swapchain::state().logical_extent;
        }

        // false: no image this tick
        bool acquire(u32_t* image_index)
        {
            if (swapchain::state().handle == VK_NULL_HANDLE && !ctx.caps.headless)
            {
                g_rebuild = true;
                return false;
            }

            frame_slot_t& slot = ctx.frames[ctx.cur_frame];
            wait_for_frame();

            if (ctx.caps.headless) { *image_index = 0; }
            else
            {
                // SUBOPTIMAL acquired the image: render and present it, rebuild after
                const VkResult res = swapchain::acquire(slot.acquire_semaphore, image_index);
                if (res == VK_SUBOPTIMAL_KHR) { g_rebuild = true; }
                else if (res == VK_ERROR_OUT_OF_DATE_KHR)
                {
                    g_rebuild = true;
                    return false;
                }
                else if (res == VK_ERROR_SURFACE_LOST_KHR)
                {
                    swapchain::recreate_surface();
                    return false;
                }
                else if (res != VK_SUCCESS)
                {
                    if (!g_acquire_failed_reported)
                    {
                        TAU_LOG_ERROR("RENDERER", "Swapchain acquire failed: {}", static_cast<i32>(res));
                        g_acquire_failed_reported = true;
                    }
                    return false;
                }
            }

            vkResetCommandPool(ctx.device, slot.command_pool, 0);
            slot.allocator.reset();
            return true;
        }

        // the signalled timeline value is what the slot's next wait_for_frame() waits on
        void submit_and_present(VkCommandBuffer cmd, frame_slot_t& frame_data, u32_t image_index)
        {
            const u64_t value = ctx.timeline_value.load() + 1;
            ctx.timeline_value.store(value, std::memory_order_release);
            submit::graphics({
                .cmd = cmd,
                .prologue = frame_data.prologue,
                .wait = ctx.caps.headless ? VK_NULL_HANDLE : frame_data.acquire_semaphore,
                .wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .signal = ctx.caps.headless ? VK_NULL_HANDLE : swapchain::state().release_semaphores[image_index],
                .render_value = value,
            });
            frame_data.target_timeline_value = value;
            if (ctx.caps.headless) { return; }

            const VkResult res = swapchain::present(image_index);
            if (res == VK_ERROR_SURFACE_LOST_KHR) { swapchain::recreate_surface(); }
            else if (res == VK_SUBOPTIMAL_KHR || res == VK_ERROR_OUT_OF_DATE_KHR) { g_rebuild = true; }
        }

        u32_t view_globals_offset_at(u32_t view_index)
        { return first_view_globals_offset() + view_index * g_globals_stride; }

        gpu::GlobalData* view_globals(u32_t view_index)
        { return reinterpret_cast<gpu::GlobalData*>(g_globals_mapped + view_globals_offset_at(view_index)); }

#define TAU_DEBUG_VIEW_CHECK(name, value, label, key, kind, output)                                                    \
    static_assert(TAU_DEBUG_VIEW_##name == value && value < std::size(DEBUG_VIEW_INFO));
        TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_CHECK)
#undef TAU_DEBUG_VIEW_CHECK

        debug_view_e view_debug_view(u32_t name_hash)
        {
            const debug_view_e* set = view_debug_views.find(name_hash);
            return set ? *set : DEFAULT_DEBUG_VIEW;
        }

        // only the post view is anti-aliased; raw and path-traced views show exact pixels
        aa_mode_e view_aa_mode(u32_t name_hash)
        {
            if (name_hash != "PrimaryView"_h) { return aa_mode_e::OFF; }
            const debug_view_e v = view_debug_view(name_hash);
            if (v == debug_view_e::PATH_TRACED || debug_view_raw(v)) { return aa_mode_e::OFF; }
            return settings::get().aa.mode;
        }

        render_view_t build_view(const pending_view_t& p)
        {
            render_view_t v;
            v.name_hash = p.name_hash;
            v.extent = p.desc.extent.width && p.desc.extent.height ? p.desc.extent : g_render_extent;
            const f32 aspect =
                v.extent.height ? static_cast<f32>(v.extent.width) / static_cast<f32>(v.extent.height) : 1.0f;
            const camera_system::camera_matrices_t m = camera_system::matrices(
                p.desc.position, p.desc.forward, p.desc.up, p.desc.fov_deg, aspect, p.desc.z_near);
            v.view = m.view;
            v.projection = m.projection;
            v.unjittered_projection = m.projection;
            v.position = p.desc.position;
            v.z_near = p.desc.z_near;
            v.camera_key = p.camera_key;
            v.aa_mode = view_aa_mode(p.name_hash);
            v.jitter = aa::jitter(v.aa_mode, g_noise_frame + noise_offset());
            const bool jittered = v.jitter.x != 0.0f || v.jitter.y != 0.0f;
            if (jittered && v.extent.width && v.extent.height)
            {
                // an NDC translation after the projection (any projection): clip.xy += 2 jitter / size x clip.w
                const vec2 ndc = vec2(2.0f * v.jitter.x / static_cast<f32>(v.extent.width),
                                      2.0f * v.jitter.y / static_cast<f32>(v.extent.height));
                for (int c = 0; c < 4; c++)
                {
                    v.projection[c][0] += ndc.x * v.projection[c][3];
                    v.projection[c][1] += ndc.y * v.projection[c][3];
                }
            }
            v.view_proj = jittered ? v.projection * v.view : m.view_proj;
            return v;
        }

        void fill_view_camera(gpu::GlobalData& globals, const render_view_t& view)
        {
            gpu::GlobalData* slot = &globals;
            const render_view_t& sub = view;
            slot->view = sub.view;
            slot->projection = sub.projection;

            const mat4 final_view_proj = g_pre_rotation * sub.view_proj;
            slot->view_proj = final_view_proj;
            slot->jitter = sub.jitter;
            // last frame's, kept per view
            const prev_view_t* prev = g_prev_views.find(sub.name_hash);
            slot->prev_view_proj = prev ? prev->view_proj : final_view_proj;
            slot->prev_jitter = prev ? prev->jitter : sub.jitter;
            g_prev_views[sub.name_hash] = {final_view_proj, sub.jitter};

            // the rotation alone: the camera at the origin
            mat4 view_rot = sub.view;
            view_rot[3] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
            slot->inv_view_proj_rel = inverse(g_pre_rotation * sub.projection * view_rot);

            slot->render_size = {sub.extent.width, sub.extent.height};
            slot->inv_render_size = vec2(sub.extent.width ? 1.0f / static_cast<f32>(sub.extent.width) : 0.0f,
                                         sub.extent.height ? 1.0f / static_cast<f32>(sub.extent.height) : 0.0f);
            slot->camera_pos = vec4(sub.position, 0.0f);
        }

        // a jittered view's globals as filled, the projection without the jitter
        void fill_overlay_globals(gpu::GlobalData& dst, const gpu::GlobalData& src, const render_view_t& view)
        {
            dst = src;
            const mat4 view_proj = view.unjittered_projection * view.view;
            dst.projection = view.unjittered_projection;
            dst.view_proj = g_pre_rotation * view_proj;
            dst.jitter = vec2();
            mat4 view_rot = view.view;
            view_rot[3] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
            dst.inv_view_proj_rel = inverse(g_pre_rotation * view.unjittered_projection * view_rot);
        }
    } // namespace

    void register_producer(u32_t name_hash, i32 order, producer_fn_t fn)
    {
        for (producer_t& p : g_producers)
        {
            if (p.name_hash == name_hash)
            {
                p.order = order;
                p.fn = fn;
                return;
            }
        }
        g_producers.push_back({name_hash, order, fn});
        std::sort(g_producers.begin(), g_producers.end(), [](const producer_t& a, const producer_t& b)
                  { return a.order != b.order ? a.order < b.order : a.name_hash < b.name_hash; });
    }

    namespace
    {
        // producers whose code is in that module
        u32_t remove_producers_of(void* module_base)
        {
            const auto first =
                std::remove_if(g_producers.begin(), g_producers.end(), [module_base](const producer_t& p)
                               { return os::module_base_of(reinterpret_cast<const void*>(p.fn)) == module_base; });
            const u32_t removed = static_cast<u32_t>(g_producers.end() - first);
            g_producers.erase(first, g_producers.end());
            return removed;
        }

        const modules::unload_hook_registrar_t g_unload({"render feature(s)", &remove_producers_of});
    } // namespace

    void init()
    {
        if (!ctx.caps.headless)
        {
            g_render_extent = swapchain::state().extent;
            g_logical_extent = swapchain::state().logical_extent;
        }

        void* tracy = nullptr;
#ifdef TAU_ENABLE_PROFILING
        VkCommandPoolCreateInfo tracy_pool_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = ctx.queue_fam_indices.graphics_family.value(),
        };

        VkCommandPool tracy_pool;
        vkCreateCommandPool(ctx.device, &tracy_pool_info, nullptr, &tracy_pool);

        VkCommandBufferAllocateInfo tracy_alloc_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = tracy_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };

        VkCommandBuffer tracy_cmd;
        vkAllocateCommandBuffers(ctx.device, &tracy_alloc_info, &tracy_cmd);

        tracy_vk_ctx = TracyVkContext(ctx.physical_device, ctx.device, ctx.graphics_queue, tracy_cmd);
        tracy = tracy_vk_ctx;

        vkDestroyCommandPool(ctx.device, tracy_pool, nullptr);
#endif
        g_cache = graph::create_cache();
        graph::set_profiler(g_cache, tracy);

        auto create_mapped_buffer = [](const char* name, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                                       VmaAllocation& alloc, void*& mapped_mem)
        {
            VkBufferCreateInfo buf_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            VmaAllocationCreateInfo alloc_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };

            VmaAllocationInfo vma_alloc_info;
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &buf_info, &alloc_info, &buffer, &alloc, &vma_alloc_info));
            device::name(buffer, VK_OBJECT_TYPE_BUFFER, name);
            device::name_allocation(alloc, name);
            mapped_mem = vma_alloc_info.pMappedData;
        };

        VkDeviceSize min_alignment = ctx.properties.limits.minUniformBufferOffsetAlignment;
        g_globals_stride = static_cast<u32_t>((sizeof(gpu::GlobalData) + min_alignment - 1) & ~(min_alignment - 1));

        void* mapped_global_data;
        create_mapped_buffer("GlobalData", g_globals_stride * MAX_FRAMES_IN_FLIGHT * MAX_VIEWS_PER_FRAME,
                             VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, g_globals_buffer,
                             g_globals_alloc, mapped_global_data);

        g_globals_mapped = static_cast<u8*>(mapped_global_data);

        VkDescriptorBufferInfo ubo_info = {
            .buffer = g_globals_buffer,
            .offset = 0,
            .range = sizeof(gpu::GlobalData),
        };

        VkWriteDescriptorSet write_desc = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = bindless::frame_set(),
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &ubo_info,
        };
        vkUpdateDescriptorSets(ctx.device, 1, &write_desc, 0, nullptr);

        // before any mesh or material loads: they register their parts and rows
        geometry::init();
        materials::init();
        post::init();
        ray_view::init();
        path_trace::init();
        hiz::init();
        visbuffer::init();
        lighting::init();
        world_grid::init();
        light_grid::init();
        dir_light_shadows::init();
        dir_light_shadow_filter::init();
        light_shadows::init();
        gi::init();
        gi_screen::init();
        reflections::init();
        reflection_probes::init();
        volumetrics::init();
        transparency::init();
        gi_occlusion::init();
        exposure::init();
        sky::init();
        noise::init();
        skinning::init();

        g_fallbacks.default_tex = assets::pin(assets::load<texture_t>("engine://assets/textures/default_white.png"));
        g_fallbacks.texture = assets::pin(assets::load<texture_t>(FALLBACK_TEXTURE_PATH));
        g_fallbacks.mesh = assets::pin(assets::load<mesh_t>(FALLBACK_MESH_PATH));
        g_fallbacks.material = assets::pin(assets::load<material_t>(FALLBACK_MATERIAL_PATH));
        g_fallbacks.default_material = assets::pin(assets::load<material_t>(DEFAULT_MATERIAL_PATH));

        overlay::init();
        outline::init();
        decals::init();
    }

    void reset_assets()
    {
        post::shutdown();
        ray_view::shutdown();
        path_trace::shutdown();
        hiz::shutdown();
        visbuffer::shutdown();
        lighting::shutdown();
        light_grid::shutdown();
        world_grid::shutdown();
        dir_light_shadows::shutdown();
        dir_light_shadow_filter::shutdown();
        light_shadows::shutdown();
        gi::shutdown();
        gi_occlusion::shutdown();
        gi_screen::shutdown();
        reflections::shutdown();
        reflection_probes::shutdown();
        volumetrics::shutdown();
        transparency::shutdown();
        exposure::shutdown();
        sky::shutdown();
        profile_blend::shutdown();
        noise::shutdown();
        outline::shutdown();
        decals::shutdown();
        skinning::shutdown();
        assets::unpin(g_fallbacks.default_tex);
        assets::unpin(g_fallbacks.texture);
        assets::unpin(g_fallbacks.mesh);
        assets::unpin(g_fallbacks.material);
        assets::unpin(g_fallbacks.default_material);
    }

    void shutdown()
    {
        geometry::shutdown();
        materials::shutdown();
        overlay::shutdown();
        graph::destroy_cache(g_cache);
        g_cache = nullptr;

        if (g_globals_buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, g_globals_buffer, g_globals_alloc); }
        g_globals_buffer = VK_NULL_HANDLE;

#ifdef TAU_ENABLE_PROFILING
        if (tracy_vk_ctx) { TracyVkDestroy(tracy_vk_ctx); }
        tracy_vk_ctx = nullptr;
#endif
    }

    void begin()
    {
        if (image_acquired || (swapchain::state().handle == VK_NULL_HANDLE && !ctx.caps.headless)) { return; }
        image_acquired = acquire(&acquired_index);
    }

    void on_window_resized() { g_rebuild = true; }

    namespace
    {
        // the colour and depth with last frame's beside them; the depth comes from the visibility buffer; last frame's
        // colour only where it held the lit image (screen reuse reads it as radiance)
        void declare_scene(graph::graph_t& g, targets_t& t, VkExtent2D extent, const history::history_t& h)
        {
            t.history = h;
            const history::pair_t color = history::persistent_pair(
                g, h, "SceneColor",
                {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                 .width = extent.width,
                 .height = extent.height,
                 .clear = {.color = {{0.18f, 0.18f, 0.18f, 1.0f}}},
                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
            t.scene_color = color.current;
            const bool* lit = g_scene_lit.find(h.view_hash);
            t.prev.color = color.valid && lit && *lit ? color.previous : graph::image_h{};
            // reverse depth: far is 0; transfer both ways for G-buffer dumps and loads
            const history::pair_t depth = history::persistent_pair(
                g, h, "SceneDepth",
                {.format = ctx.depth_format,
                 .width = extent.width,
                 .height = extent.height,
                 .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
            t.scene_depth = depth.current;
            t.prev.depth = depth.previous;
        }

        // a neutral grey under debug views, or where nothing is shaded
        void clear_color(graph::graph_t& g, const targets_t& t)
        {
            const graph::pass_h pass = graph::add_pass(g, "SceneClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, t.scene_color, graph::access_e::COLOR_WRITE, graph::load_e::CLEAR);
        }

        // exposure, sky and directional light; zero without a scene
        void fill_view_lighting(gpu::GlobalData& globals, const render_scene_t* rs, const exposure::values_t& ex)
        {
            globals.exposure = ex.exposure;
            globals.prev_exposure = ex.prev_exposure;
            globals.ambient_scale = settings::get().lighting.ambient_scale;
            globals.flags = settings::get().gi.surface ? 0u : TAU_GLOBAL_NO_SURFACE_GI;
            globals.ltc_lut = lighting::ltc_lut();
            globals.noise_frame = g_noise_frame;
            globals.noise_offset = noise_offset();
            globals.blue_noise = noise::blue_noise();
            if (!rs) { return; }
            globals.sky_radiance = vec4(rs->environment.sky_radiance, 0.0f);
            if (!rs->dir_light.valid || !settings::get().lighting.dir_light) { return; }
            globals.dir_light_flags = TAU_DIR_LIGHT_VALID | (rs->dir_light.shadows ? TAU_DIR_LIGHT_SHADOWS : 0u);
            globals.dir_light_direction = vec4(rs->dir_light.direction, 0.0f);
            globals.dir_light_illuminance = vec4(rs->dir_light.color, 0.0f);
            globals.dir_light_cos = rs->dir_light.cos_radius;
        }

        // nothing drew the depth: far everywhere
        void clear_depth(graph::graph_t& g, const targets_t& t)
        {
            const graph::pass_h pass = graph::add_pass(g, "DepthClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, t.scene_depth, graph::access_e::DEPTH_WRITE, graph::load_e::CLEAR);
        }

        // a frame that did not compile records only this: the swapchain image cleared and presentable (the submit
        // still signals the frame's timeline)
        void record_fallback(VkCommandBuffer cmd, const inputs_t& in)
        {
            if (in.swapchain == VK_NULL_HANDLE) { return; }
            VkImageMemoryBarrier2 barrier = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = in.swapchain,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkDependencyInfo dependency = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = 1,
                .pImageMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(cmd, &dependency);
            const VkRenderingAttachmentInfo color = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = in.swapchain_view,
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = OUTPUT_CLEAR,
            };
            const VkRenderingInfo rendering = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = {{0, 0}, swapchain::state().extent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &color,
            };
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdEndRendering(cmd);
            barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            barrier.dstAccessMask = 0;
            barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }

        void report_failure(const char* which)
        {
            if (!g_failed_reported) { TAU_LOG_ERROR("RENDERER", "The {} graph did not compile, see above", which); }
            g_failed_reported = true;
        }

        // false: it did not compile, the frame records only the fallback
        bool record_world(VkCommandBuffer cmd, world_t& world, const render_view_t* primary)
        {
            graph::graph_t& w = g_world_graph;
            graph::begin(w, g_cache, ctx.cur_frame);
            // deformed copies (their BLASes refit after), parts (and BLAS work), materials, then the world's
            // instances (TLAS rows name BLASes and material rows)
            skinning::build(w);
            geometry::build(w);
            materials::build(w);
            render_scene_t* rs = world.render_scene;
            if (rs)
            {
                scene::derive(*rs);
                // publishes its lights' tiles into their rows
                light_shadows::update(w, *rs, primary, frame_dt());
                scene::build(*rs, w);
            }

            cpu_timers::set(cpu_timers::stage_e::GRAPH_COMPILE);
            const bool compiled = graph::compile(w);
            cpu_timers::set(cpu_timers::stage_e::GRAPH_RECORD);
            graph::execute(w, cmd);
            skinning::commit(w);
            geometry::commit(w);
            materials::commit(w);
            if (rs) { scene::commit(*rs, w); }
            return compiled;
        }

        // once a frame, after the view graph ran or in its place: what it did not run is redone (their state as before
        // the frame, or started over)
        void commit_view(const graph::graph_t& g)
        {
            light_shadows::commit(g);
            dir_light_shadows::commit(g);
            sky::commit(g);
            geometry_cull::commit(g);
            volumetrics::commit(g);
            gi::commit(g);
            reflection_probes::commit(g);
            path_trace::commit(g);
            exposure::commit(g);
            history::commit(g);
        }

        void record_graph(VkCommandBuffer cmd, world_t& world, const inputs_t& in)
        {
            cpu_timers::set(cpu_timers::stage_e::GRAPH_BUILD);
            graph::begin_frame(g_cache);
            ecs::registry_t& reg = world.registry;
            const render_scene_t* rs = world.render_scene;

            targets_t t;
            t.primary_view_hash = in.post_view_hash;
            history::view_input_t hv = {.view_hash = in.post_view_hash, .extent = in.output_extent};
            const render_view_t* primary = nullptr;
            for (const render_view_t& v : frame_views)
            {
                if (v.name_hash != in.post_view_hash) { continue; }
                primary = &v;
                hv.position = v.position;
                hv.forward = -vec3(v.view[0][2], v.view[1][2], v.view[2][2]);
                hv.camera_key = v.camera_key;
            }

            if (!record_world(cmd, world, primary))
            {
                report_failure("world");
                record_fallback(cmd, in);
                // no view graph: the light shadow faces the world build picked are picked again
                graph::begin(g_graph, g_cache, ctx.cur_frame);
                commit_view(g_graph);
                return;
            }

            cpu_timers::set(cpu_timers::stage_e::GRAPH_BUILD);
            graph::graph_t& g = g_graph;
            graph::begin(g, g_cache, ctx.cur_frame);
            // the world graph's tables as this graph's resources
            geometry::import(g);
            materials::import(g);
            if (world.render_scene) { scene::import(*world.render_scene, g); }
            t.tables = {rs ? scene::instances(*rs) : graph::buffer_h{}, geometry::parts(g), materials::rows(g)};
            sky::build(g, t, rs);
            hv.scene = rs ? rs->generation : 0;
            const history::history_t h = history::begin(hv, g_frame_number);
            const view_profile_t& profile = profile_blend::resolve(
                in.post_view_hash, post::base_profile(rs, in.post_enabled), rs, in.post_view_pos);
            const u32_t view_count = static_cast<u32_t>(std::max<std::size_t>(frame_views.size(), 1));
            u32_t globals_offsets[MAX_VIEWS_PER_FRAME];
            for (u32_t view_idx = 0; view_idx < view_count; view_idx++)
            {
                globals_offsets[view_idx] = view_globals_offset_at(view_idx);
            }
            const exposure::values_t ex = exposure::begin(g, in.post_view_hash, profile, h.restart, g_globals_buffer,
                                                          {globals_offsets, view_count});

            // the addresses as built (a table may have grown), before the GPU reads any view's globals
            for (u32_t view_idx = 0; view_idx < std::max<std::size_t>(frame_views.size(), 1); view_idx++)
            {
                gpu::GlobalData* globals = view_globals(view_idx);
                globals->tlas = rs ? scene::tlas_address(*rs) : 0;
                globals->instances = rs ? table::address(rs->instances, 0) : 0;
                globals->mesh_parts = geometry::parts_address();
                globals->material_rows = materials::rows_address();
                globals->material_heap = material_heap::address();
                fill_view_lighting(*globals, rs, ex);
            }

            declare_scene(g, t, in.output_extent, h);
            const swapchain::swapchain_t& sc = swapchain::state();
            if (in.swapchain != VK_NULL_HANDLE)
            {
                t.swapchain = graph::import_image(
                    g, "Swapchain", in.swapchain, in.swapchain_view,
                    {.format = sc.format, .width = sc.extent.width, .height = sc.extent.height, .clear = OUTPUT_CLEAR},
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            }
            if (in.to_swapchain && t.swapchain.valid())
            {
                t.final_output = t.swapchain;
                t.final_is_swapchain = true;
            }
            else
            {
                // drawn, overlays over it; sampled by the editor's viewport, copied by readbacks
                t.final_output =
                    graph::persistent_image(g, "OutputTarget",
                                            {.format = sc.format,
                                             .width = in.output_extent.width,
                                             .height = in.output_extent.height,
                                             .clear = OUTPUT_CLEAR,
                                             .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
                                            in.output_hash);
            }

            const debug_view_e debug_view = view_debug_view(in.post_view_hash);
            const debug_view_kind_e kind = debug_view_info(debug_view).kind;
            const bool luminance_view = debug_view == debug_view_e::LUMINANCE;
            // the path tracer in place of the lighting, the raster passes still drawn (depth, picking, outline)
            const bool traced = debug_view == debug_view_e::PATH_TRACED;
            // LIT views keep the lighting: it is the next frame's screen reuse
            const bool shaded = kind != debug_view_kind_e::UNLIT;
            if (!shaded) { clear_color(g, t); }
            if (!g_debug_view_ignored_reported)
            {
                for (const auto [name_hash, v] : view_debug_views)
                {
                    if (name_hash == in.post_view_hash || v == DEFAULT_DEBUG_VIEW) { continue; }
                    TAU_LOG_WARN("RENDERER",
                                 "A debug view is set on view {:#010x}, not the post view: only the post "
                                 "view draws one",
                                 name_hash);
                    g_debug_view_ignored_reported = true;
                    break;
                }
            }
            // around the main view (the post view)
            light_grid::build(g, t, rs, hv.position, in.post_view_hash);
            const bool drawn = visbuffer::build(g, t, rs, in.post_view_hash, debug_view);
            if (!drawn) { clear_depth(g, t); }
            if (drawn && primary) { dir_light_shadows::build(g, t, rs, *primary, debug_view, !h.valid); }
            light_shadows::build(g, t, rs, in.post_view_hash, debug_view);
            // the medium, and the froxels' source the GI's world passes read (last frame's)
            volumetrics::begin(g, t, rs, primary);
            // around the main view: its cascades, cells and shadows
            gi::build(g, t, rs, hv.position, ex.latest, h.cut);
            // their hits read the GI's world data
            reflection_probes::build(g, t, rs, hv.position, ex.latest);
            // the froxels read the GI's world data; the screen GI's rays read them
            volumetrics::build(g, t);
            // no world data: no screen GI kept either
            if (!t.gi.cache.valid()) { gi_screen::release(g); }
            size_t i = 0;
            for (; i < g_producers.size() && g_producers[i].order < FEATURE_ORDER_LIGHTING; i++)
            {
                g_producers[i].fn(g, t, reg);
            }
            // the G-buffer as the producers above left it
            if (drawn && primary) { dir_light_shadow_filter::build(g, t, *primary, debug_view); }
            if (drawn && primary && shaded && !traced)
            {
                gi_screen::build(g, t, *primary, debug_view);
                reflections::build(g, t, *primary);
            }
            const bool lit = traced ? path_trace::build(g, t, rs, in.post_view_hash, h.restart)
                                    : shaded && drawn && lighting::build(g, t, in.post_view_hash);
            // nothing in front of the sky
            const bool sky_only = shaded && !traced && !drawn && rs != nullptr;
            if (sky_only) { sky::background(g, t); }
            else if (shaded && !lit) { clear_color(g, t); }
            // the lit image stays the next frame's screen reuse source: fog and transparency draw into other targets
            const bool fogged = (lit || sky_only) && !traced && volumetrics::apply(g, t, in.post_view_hash, debug_view);
            if ((lit || sky_only) && !traced && (debug_view == debug_view_e::OFF || luminance_view) && primary)
            {
                transparency::build(g, t, world.render_scene, *primary, fogged);
            }
            // where the producers (captures) see it, like the lit HDR
            gi::view(g, t, in.post_view_hash, debug_view);
            gi_screen::view(g, t, in.post_view_hash, debug_view);
            reflections::view(g, t, in.post_view_hash, debug_view);
            reflection_probes::view(g, t, in.post_view_hash, debug_view);

            for (; i < g_producers.size() && g_producers[i].order < FEATURE_ORDER_AFTER_POST; i++)
            {
                g_producers[i].fn(g, t, reg);
            }
            ray_view::build(g, t, rs, in.post_view_hash, debug_view);
            const bool raw = debug_view_raw(debug_view);
            // the lit HDR as post reads it; LIT views keep the lit image's exposure
            exposure::build(g, t, (lit || sky_only) && kind == debug_view_kind_e::SHADED, luminance_view);
            post::build(g, t,
                        {
                            .scene = rs,
                            .view_hash = in.post_view_hash,
                            .position = in.post_view_pos,
                            .profile = &profile,
                            .effects = in.post_enabled && !raw,
                            .raw = raw,
                            .aa = {// the path tracer's image as it converged
                                   .mode = primary ? primary->aa_mode : aa_mode_e::OFF,
                                   .jitter = primary ? primary->jitter : vec2(),
                                   .history = h,
                                   .motion = t.gbuffer.motion,
                                   .depth = t.scene_depth,
                                   .prev_depth = t.prev.depth}
            });
            for (; i < g_producers.size(); i++) { g_producers[i].fn(g, t, reg); }
            // the history pairs this frame left out (a feature off, another AA mode) are freed
            history::end_frame(g, g_frame_number);

            cpu_timers::set(cpu_timers::stage_e::GRAPH_COMPILE);
            const bool compiled = graph::compile(g);
            cpu_timers::set(cpu_timers::stage_e::GRAPH_RECORD);
            if (!compiled)
            {
                report_failure("view");
                record_fallback(cmd, in);
                commit_view(g);
                return;
            }
            g_failed_reported = false;
            g_scene_lit[in.post_view_hash] = lit || sky_only;

            // the cascades' addresses and slots exist once compiled
            for (u32_t view_idx = 0; view_idx < std::max<std::size_t>(frame_views.size(), 1); view_idx++)
            {
                dir_light_shadows::fill_globals(g, t, *view_globals(view_idx));
                light_shadows::fill_globals(g, t, *view_globals(view_idx));
                sky::fill_globals(g, t, *view_globals(view_idx));
                gi::fill_globals(g, t, *view_globals(view_idx));
                reflections::fill_globals(t, *view_globals(view_idx));
                reflection_probes::fill_globals(g, t, *view_globals(view_idx));
                volumetrics::fill_globals(g, t, *view_globals(view_idx));
            }
            // the overlays' copies of the jittered views, once those are complete
            for (u32_t view_idx = 0; view_idx < frame_views.size(); view_idx++)
            {
                const u32_t* overlay = g_overlay_offsets[ctx.cur_frame].find(frame_views[view_idx].name_hash);
                if (overlay == nullptr) { continue; }
                fill_overlay_globals(*reinterpret_cast<gpu::GlobalData*>(g_globals_mapped + *overlay),
                                     *view_globals(view_idx), frame_views[view_idx]);
            }

            g_output_texture_ids.clear();
            if (!t.final_is_swapchain) { g_output_texture_ids[in.output_hash] = graph::sampled_id(g, t.final_output); }

            graph::execute(g, cmd);
            commit_view(g);
        }
    } // namespace

    void render(world_t& world)
    {
        ZoneScoped;
        const cpu_timers::scope_t stage(cpu_timers::stage_e::RENDER_PREP);

        pending_views.clear();
        pending_views.swap(submitted_views);

        frame_outputs.clear();
        frame_outputs.swap(submitted_outputs);

        // an EMA, clamped against hitches; an empty first frame counts as 60 Hz
        const f32 raw_dt = static_cast<f32>(time::get_dt());
        const f32 dt = std::clamp(raw_dt > 0.0f ? raw_dt : 1.0f / 60.0f, 1e-3f, 0.25f);
        g_dt_smooth = g_dt_smooth > 0.0f ? g_dt_smooth + (dt - g_dt_smooth) * 0.05f : dt;

        settings::refresh();
        const bool vsync = settings::get().renderer.vsync;
        if (vsync != swapchain::vsync() && !ctx.caps.headless)
        {
            swapchain::set_vsync(vsync);
            g_rebuild = true;
        }
        // a held image is presented first
        if (g_rebuild && !image_acquired) { resize_swapchain(); }

        u64_t completed_frame = 0;
        vkGetSemaphoreCounterValue(ctx.device, ctx.timeline_semaphore, &completed_frame);
        deletion::process(completed_frame);
        material_heap::begin_frame();

        save_pipeline_cache_when_settled();

        u32_t index = acquired_index;
        if (!image_acquired && !acquire(&index))
        {
            if (g_rebuild) { resize_swapchain(); }
            return;
        }

        frame_slot_t& frame_data = ctx.frames[ctx.cur_frame];
        VkCommandBuffer cmd = frame_data.cmd;

        VkCommandBufferBeginInfo cmd_begin_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        renderdoc::frame_begin();
        vkBeginCommandBuffer(cmd, &cmd_begin_info);

#ifdef TAU_ENABLE_PROFILING
        TracyVkCollect(tracy_vk_ctx, cmd);
#endif
        gpu_timers::begin_frame(cmd, ctx.cur_frame);

        g_pre_rotation = swapchain::pre_rotation();

        const bool has_primary =
            std::ranges::any_of(pending_views, [](const pending_view_t& p) { return p.name_hash == "PrimaryView"_h; });
        if (!has_primary)
        {
            const scene_camera_t* cam = world.render_scene ? &world.render_scene->camera : nullptr;
            if (cam && cam->valid)
            {
                pending_views.push_back({
                    "PrimaryView"_h,
                    {.position = cam->position,
                      .forward = cam->forward,
                      .up = cam->up,
                      .fov_deg = cam->fov_deg,
                      .z_near = cam->near_plane},
                    cam->entity_key
                });
            }
        }
        frame_views.clear();
        for (const pending_view_t& p : pending_views) { frame_views.push_back(build_view(p)); }

        // a jittered view takes a second slot (its overlays' unjittered globals)
        u32_t slots = static_cast<u32_t>(frame_views.size());
        for (const render_view_t& v : frame_views) { slots += v.jitter.x != 0.0f || v.jitter.y != 0.0f ? 1u : 0u; }
        if (slots > MAX_VIEWS_PER_FRAME)
        {
            TAU_LOG_FATAL("RENDERER", "Submitted {} views need {} globals slots, MAX_VIEWS_PER_FRAME is {}",
                          frame_views.size(), slots, MAX_VIEWS_PER_FRAME);
            abort();
        }

        flat_map_t<u32_t>& overlay_offsets = g_overlay_offsets[ctx.cur_frame];
        overlay_offsets.clear();
        u32_t overlay_slot = static_cast<u32_t>(frame_views.size());
        for (const render_view_t& v : frame_views)
        {
            if (v.jitter.x != 0.0f || v.jitter.y != 0.0f)
            {
                overlay_offsets[v.name_hash] = view_globals_offset_at(overlay_slot++);
            }
        }

        flat_map_t<u32_t>& offsets = g_view_offsets[ctx.cur_frame];
        offsets.clear();
        for (u32_t view_idx = 0; view_idx < frame_views.size(); view_idx++)
        {
            offsets[frame_views[view_idx].name_hash] = view_globals_offset_at(view_idx);

            gpu::GlobalData* globals = view_globals(view_idx);
            *globals = {};
            fill_view_camera(*globals, frame_views[view_idx]);
            globals->time = static_cast<f32>(time::time);
        }

        tau::active_arena = &frame_data.allocator;

        // headless: offscreen target, size from the runner
        const output_target_t default_output = ctx.caps.headless ? output_target_t{"HeadlessOutput"_h, {1280, 720}}
                                                                 : output_target_t{"Swapchain"_h, swapchain::state().extent};
        output_target_t final_output = frame_outputs.empty() ? default_output : frame_outputs[0];
        bool output_to_swapchain = (final_output.target_hash == "Swapchain"_h);
        if (output_to_swapchain || final_output.extent.width == 0 || final_output.extent.height == 0)
        {
            final_output.extent = swapchain::state().extent;
        }
        g_render_extent = final_output.extent;

        inputs_t inputs;
        inputs.post_view_hash = "PrimaryView"_h;
        for (const render_view_t& v : frame_views)
        {
            if (v.name_hash == "PrimaryView"_h)
            {
                inputs.post_view_pos = v.position;
                break;
            }
        }
        const bool* post_flag = view_post_processing.find(inputs.post_view_hash);
        inputs.post_enabled = post_flag == nullptr || *post_flag;

        if (!ctx.caps.headless)
        {
            inputs.swapchain = swapchain::state().images[index];
            inputs.swapchain_view = swapchain::state().views[index];
        }
        inputs.to_swapchain = output_to_swapchain;
        inputs.output_hash = final_output.target_hash;
        inputs.output_extent = g_render_extent;
        record_graph(cmd, world, inputs);

        cpu_timers::set(cpu_timers::stage_e::SUBMIT);
        gpu_timers::end_frame(cmd);
        vkEndCommandBuffer(cmd);

        tau::active_arena = nullptr;

        submit_and_present(cmd, frame_data, index);
        renderdoc::frame_end();

        advance_frame();
        history::collect(++g_frame_number);
        g_noise_frame++;
        image_acquired = false;

        if (g_rebuild) { resize_swapchain(); }
    }

    void use_tables(graph::graph_t& g, graph::pass_h pass, const targets_t& t)
    {
        for (const graph::buffer_h h : {t.tables.instances, t.tables.parts, t.tables.materials})
        {
            if (h.valid()) { graph::use(g, pass, h, graph::access_e::STORAGE_READ); }
        }
    }

    void submit_output_target(u32_t target_hash, VkExtent2D extent)
    {
        if (extent.width == 0 || extent.height == 0) { extent = swapchain::state().extent; }

        g_render_extent = extent;
        g_logical_extent = extent;

        submitted_outputs.push_back({target_hash, extent});
    }

    u32_t get_target_texture_id(u32_t name_hash)
    {
        const u32_t* id = g_output_texture_ids.find(name_hash);
        return id ? *id : BINDLESS_NULL_HANDLE;
    }

    void set_view_debug_view(u32_t view_name_hash, debug_view_e debug_view)
    { view_debug_views[view_name_hash] = debug_view; }

    void cut_view(u32_t view_name_hash) { history::cut(view_name_hash); }

    void set_view_post_processing(u32_t view_name_hash, bool enabled)
    { view_post_processing[view_name_hash] = enabled; }

    void submit_view(u32_t name_hash, const view_desc_t& desc) { submitted_views.push_back({name_hash, desc, 0}); }

    f32 frame_dt() { return g_dt_smooth > 0.0f ? g_dt_smooth : 1.0f / 60.0f; }

    f32 history_dt()
    {
        // below 144 Hz the histories keep 144 Hz's frame counts: less noise for a slower response
        constexpr f32 FLOOR_HZ = 144.0f;
        const f32 rate = measure::get().history_rate;
        return rate > 0.0f ? 1.0f / rate : std::min(frame_dt(), 1.0f / FLOOR_HZ);
    }

    u64_t frame_number() { return g_frame_number; }

    u32_t noise_frame() { return g_noise_frame; }

    void restart_noise() { g_noise_frame = 0; }

    const gpu::GlobalData* find_view_globals(u32_t view_name_hash)
    {
        const u32_t* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash);
        return offset ? reinterpret_cast<const gpu::GlobalData*>(g_globals_mapped + *offset) : nullptr;
    }

    bool find_view_globals_offset(u32_t view_name_hash, u32_t& out)
    {
        const u32_t* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash);
        if (offset == nullptr) { return false; }
        out = *offset;
        return true;
    }

    bool find_overlay_globals_offset(u32_t view_name_hash, u32_t& out)
    {
        const u32_t* offset = g_overlay_offsets[ctx.cur_frame].find(view_name_hash);
        if (offset == nullptr) { return find_view_globals_offset(view_name_hash, out); }
        out = *offset;
        return true;
    }

    u32_t view_globals_offset(u32_t view_name_hash)
    {
        const u32_t* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash ? view_name_hash : "PrimaryView"_h);
        return offset != nullptr ? *offset : first_view_globals_offset();
    }

    u32_t first_view_globals_offset() { return ctx.cur_frame * MAX_VIEWS_PER_FRAME * g_globals_stride; }

    VkExtent2D render_extent() { return g_render_extent; }
    VkExtent2D logical_extent() { return g_logical_extent; }

    const fallbacks_t& fallbacks() { return g_fallbacks; }
} // namespace tau::renderer::frame
