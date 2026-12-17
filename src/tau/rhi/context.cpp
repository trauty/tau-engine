#include "context.h"

#include "tau/os.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/static_image.h"
#include "tau/rhi/swapchain.h"
#include "tau/rhi/transfer.h"
#include "tau/vfs.h"
#include "tau/window.h"

#include <SDL3/SDL_vulkan.h>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <vulkan/vk_enum_string_helper.h>

namespace tau::renderer
{
    context_t ctx;

    void vk_failed(const char* call, const char* file, i32 line, VkResult result)
    {
        TAU_LOG_FATAL("VULKAN", "{} failed: {} ({}) at {}:{}", call, string_VkResult(result), static_cast<i32>(result),
                      file, line);
        std::abort();
    }

    const char* result_name(VkResult result) { return string_VkResult(result); }

    namespace
    {
        bool frame_slot_ready = false;
        // in sampled slot 0 (TAU_BINDLESS_NONE): an unchecked 2D read of none is black
        static_image::image_t g_none_image;

        VkFormat find_depth_format()
        {
            VkFormat formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT};
            for (VkFormat format : formats)
            {
                VkFormatProperties props;
                vkGetPhysicalDeviceFormatProperties(ctx.physical_device, format, &props);
                if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) { return format; }
            }
            return VK_FORMAT_UNDEFINED;
        }

        void init_slot(frame_slot_t& slot)
        {
            VkCommandPoolCreateInfo cmd_pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            cmd_pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            cmd_pool_info.queueFamilyIndex = static_cast<u32>(ctx.queue_fam_indices.graphics_family.value());
            VK_CHECK(vkCreateCommandPool(ctx.device, &cmd_pool_info, nullptr, &slot.command_pool));

            VkCommandBufferAllocateInfo cmd_buf_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cmd_buf_info.commandPool = slot.command_pool;
            cmd_buf_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cmd_buf_info.commandBufferCount = 2;
            VkCommandBuffer cmds[2];
            VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cmd_buf_info, cmds));
            slot.cmd = cmds[0];
            slot.prologue = cmds[1];

            VkSemaphoreCreateInfo sem_info = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VK_CHECK(vkCreateSemaphore(ctx.device, &sem_info, nullptr, &slot.acquire_semaphore));

            slot.allocator.init(2048 * 1024);
        }

        void shutdown_slot(frame_slot_t& slot)
        {
            if (slot.command_pool != VK_NULL_HANDLE) { vkDestroyCommandPool(ctx.device, slot.command_pool, nullptr); }
            if (slot.acquire_semaphore != VK_NULL_HANDLE)
            {
                vkDestroySemaphore(ctx.device, slot.acquire_semaphore, nullptr);
            }
            slot = {};
        }
    } // namespace

    namespace
    {
        // one for every build: Debug and Release cookers write the same shaders
        constexpr const char* PIPELINE_CACHE_FILE = "user://pipeline_cache.bin";

        // only save once pipeline creation has gone quiet: a scene load creates dozens in a row
        constexpr std::chrono::seconds PIPELINE_CACHE_SETTLE{2};

        // nothing is evicted and every shader edit adds pipelines that will never be built again, so past this size
        // the file is mostly stale and is dropped and rebuilt
        // one Release session of the editor with a project comes to ~26 MB: room for a few sessions of edits
        constexpr size_t PIPELINE_CACHE_MAX_BYTES = 128u * 1024u * 1024u;

        struct pipeline_cache_stats_t
        {
            std::mutex mutex;
            u32 created_total = 0;
            f64 milliseconds_total = 0.0;
            u32 created_since_save = 0;
            std::chrono::steady_clock::time_point last_created;
        };

        pipeline_cache_stats_t g_pipeline_stats;

        // a cache from another GPU or driver is useless, not an error, check the header so no driver sees foreign data
        bool pipeline_cache_matches_device(const std::vector<char>& data)
        {
            VkPipelineCacheHeaderVersionOne header = {};
            if (data.size() < sizeof(header)) { return false; }
            std::memcpy(&header, data.data(), sizeof(header));

            VkPhysicalDeviceProperties props = {};
            vkGetPhysicalDeviceProperties(ctx.physical_device, &props);

            return header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header.vendorID == props.vendorID &&
                   header.deviceID == props.deviceID &&
                   std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
        }

        // the physical file behind user://, or empty when there is no per user folder to use
        std::filesystem::path pipeline_cache_path()
        {
            const std::string resolved = vfs::resolve(PIPELINE_CACHE_FILE);
            if (resolved.empty() || resolved == PIPELINE_CACHE_FILE) { return {}; }
            return std::filesystem::path(resolved);
        }

        void create_pipeline_cache()
        {
            std::vector<char> data;
            const std::filesystem::path path = pipeline_cache_path();
            if (!path.empty())
            {
                std::ifstream file(path, std::ios::binary);
                data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            }

            if (!data.empty() && !pipeline_cache_matches_device(data))
            {
                TAU_LOG_INFO("VULKAN", "Pipeline cache on disk is from another GPU or driver, starting empty");
                data.clear();
            }
            if (data.size() > PIPELINE_CACHE_MAX_BYTES)
            {
                TAU_LOG_INFO("VULKAN", "Pipeline cache grew to {} MB, starting empty", data.size() / (1024 * 1024));
                data.clear();
            }

            VkPipelineCacheCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                .initialDataSize = data.size(),
                .pInitialData = data.empty() ? nullptr : data.data(),
            };

            if (vkCreatePipelineCache(ctx.device, &info, nullptr, &ctx.pipeline_cache) != VK_SUCCESS)
            {
                // the data was the problem, not the cache: try once more without it
                info.initialDataSize = 0;
                info.pInitialData = nullptr;
                data.clear();
                if (vkCreatePipelineCache(ctx.device, &info, nullptr, &ctx.pipeline_cache) != VK_SUCCESS)
                {
                    ctx.pipeline_cache = VK_NULL_HANDLE; // pipelines still work, just uncached
                    TAU_LOG_WARN("VULKAN", "Could not create a pipeline cache");
                    return;
                }
            }

            if (!data.empty()) { TAU_LOG_INFO("VULKAN", "Pipeline cache: loaded {} KB", data.size() / 1024); }
        }

        void save_pipeline_cache()
        {
            if (ctx.pipeline_cache == VK_NULL_HANDLE) { return; }

            const std::filesystem::path path = pipeline_cache_path();
            if (path.empty()) { return; }

            size_t size = 0;
            if (vkGetPipelineCacheData(ctx.device, ctx.pipeline_cache, &size, nullptr) != VK_SUCCESS || size == 0)
            {
                return;
            }
            std::vector<char> data(size);
            if (vkGetPipelineCacheData(ctx.device, ctx.pipeline_cache, &size, data.data()) != VK_SUCCESS) { return; }

            if (!os::write_file_atomic(path, std::string_view(data.data(), size))) { return; }

            std::scoped_lock lock(g_pipeline_stats.mutex);
            TAU_LOG_INFO("VULKAN", "Saved pipeline cache ({} KB); {} pipelines created this session in {:.0f} ms",
                         size / 1024, g_pipeline_stats.created_total, g_pipeline_stats.milliseconds_total);
        }
    } // namespace

    void save_pipeline_cache_when_settled()
    {
        {
            std::scoped_lock lock(g_pipeline_stats.mutex);
            if (g_pipeline_stats.created_since_save == 0) { return; }
            if (std::chrono::steady_clock::now() - g_pipeline_stats.last_created < PIPELINE_CACHE_SETTLE) { return; }
            g_pipeline_stats.created_since_save = 0;
        }
        save_pipeline_cache();
    }

    void note_pipeline_created(f64 milliseconds)
    {
        std::scoped_lock lock(g_pipeline_stats.mutex);
        g_pipeline_stats.created_total++;
        g_pipeline_stats.milliseconds_total += milliseconds;
        g_pipeline_stats.created_since_save++;
        g_pipeline_stats.last_created = std::chrono::steady_clock::now();
    }

    bool init_context(const context_config_t& config, SDL_Window* window)
    {
        const device::device_config_t device_config = {
            .app_name = config.app_name,
            .validation = config.validation,
            .headless = config.headless,
            .shader_stats = config.shader_stats,
            .ray_query = config.ray_query,
            .mesh_shader = config.mesh_shader,
            .instance_exts = config.required_instance_exts,
        };
        if (!device::create(device_config, window)) { return false; }

        create_pipeline_cache();

        {
            VkPhysicalDeviceSubgroupProperties sg_props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 sg_props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg_props};
            vkGetPhysicalDeviceProperties2(ctx.physical_device, &sg_props2);

            auto has_op = [&](VkSubgroupFeatureFlagBits bit) { return (sg_props.supportedOperations & bit) != 0; };
            TAU_LOG_INFO("VULKAN",
                         "Subgroup: size={} compute_stage={} basic={} vote={} ballot={} arithmetic={} shuffle={}",
                         sg_props.subgroupSize, (sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0,
                         has_op(VK_SUBGROUP_FEATURE_BASIC_BIT), has_op(VK_SUBGROUP_FEATURE_VOTE_BIT),
                         has_op(VK_SUBGROUP_FEATURE_BALLOT_BIT), has_op(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT),
                         has_op(VK_SUBGROUP_FEATURE_SHUFFLE_BIT));
        }

        bindless::init({config.bindless_limits.max_samplers, config.bindless_limits.max_sampled_textures,
                        config.bindless_limits.max_storage_images});
        material_heap::init(config.bindless_limits.material_heap_size);
        transfer::init();
        constexpr u8 ZERO[4] = {};
        g_none_image = static_image::create({.name = "Bindless none", .format = VK_FORMAT_R8G8B8A8_UNORM}, ZERO);
        if (!g_none_image.valid()) { return false; }
        bindless::set_none_image(g_none_image.view);

        ctx.depth_format = find_depth_format();
        // before any swapchain: a minimised start still builds the swapchain pipelines for the right format
        if (ctx.caps.headless) { ctx.surface_format = {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}; }
        else if (ctx.surface != VK_NULL_HANDLE) { ctx.surface_format = swapchain::choose_format(ctx.surface); }
        ctx.surface_gamma_format = swapchain::gamma_format(ctx.surface_format.format);

        for (frame_slot_t& slot : ctx.frames) { init_slot(slot); }

        VkSemaphoreTypeCreateInfo timeline_type_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };

        VkSemaphoreCreateInfo timeline_sem_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &timeline_type_info,
        };

        VK_CHECK(vkCreateSemaphore(ctx.device, &timeline_sem_info, nullptr, &ctx.timeline_semaphore));
        ctx.timeline_value = 0;

        TAU_LOG_INFO("VULKAN", "Context initialized for GPU: {}", ctx.properties.deviceName);

        gpu_timers::init();

        pipelines::init();
        return true;
    }

    void shutdown_context()
    {
        readback::shutdown();
        gpu_timers::shutdown();
        frame_upload::shutdown();
        pipelines::shutdown();
        save_pipeline_cache();
        if (ctx.pipeline_cache != VK_NULL_HANDLE)
        {
            vkDestroyPipelineCache(ctx.device, ctx.pipeline_cache, nullptr);
            ctx.pipeline_cache = VK_NULL_HANDLE;
        }

        static_image::destroy(g_none_image);
        deletion::flush();

        if (ctx.timeline_semaphore != VK_NULL_HANDLE)
        {
            vkDestroySemaphore(ctx.device, ctx.timeline_semaphore, nullptr);
        }

        for (frame_slot_t& slot : ctx.frames) { shutdown_slot(slot); }

        // releases land in the tables below
        deletion::flush();
        transfer::shutdown();
        material_heap::shutdown();
        bindless::shutdown();

        device::destroy();
    }

    bool recreate_surface()
    {
        if (ctx.surface != VK_NULL_HANDLE)
        {
            vkDestroySurfaceKHR(ctx.instance, ctx.surface, nullptr);
            ctx.surface = VK_NULL_HANDLE;
        }
        if (!SDL_Vulkan_CreateSurface(tau::window::handle(), ctx.instance, nullptr, &ctx.surface))
        {
            TAU_LOG_WARN("VULKAN", "Failed to recreate the Vulkan surface");
            return false;
        }
        // the pipelines keep the format they were built for
        if (!swapchain::supports(ctx.surface, ctx.surface_format))
        {
            TAU_LOG_ERROR("VULKAN", "The recreated surface lacks format {}: the swapchain pipelines do not match",
                          static_cast<i32>(ctx.surface_format.format));
            ctx.surface_format = swapchain::choose_format(ctx.surface);
            ctx.surface_gamma_format = swapchain::gamma_format(ctx.surface_format.format);
        }
        return true;
    }

    void wait_for_frame()
    {
        if (frame_slot_ready) { return; }

        frame_slot_t& slot = ctx.frames[ctx.cur_frame];
        if (slot.target_timeline_value > 0)
        {
            VkSemaphoreWaitInfo wait_info = {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                .semaphoreCount = 1,
                .pSemaphores = &ctx.timeline_semaphore,
                .pValues = &slot.target_timeline_value,
            };

            vkWaitSemaphores(ctx.device, &wait_info, UINT64_MAX);
        }
        readback::collect(ctx.cur_frame);
        gpu_timers::collect(ctx.cur_frame);
        frame_upload::reset(ctx.cur_frame);

        frame_slot_ready = true;
    }

    void advance_frame()
    {
        ctx.cur_frame = (ctx.cur_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        frame_slot_ready = false;
    }

    VkDeviceAddress get_buffer_address(VkBuffer buffer)
    {
        VkBufferDeviceAddressInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = buffer,
        };
        return vkGetBufferDeviceAddress(ctx.device, &info);
    }
} // namespace tau::renderer
