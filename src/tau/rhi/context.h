#pragma once

#include "tau/defines.h"
#include "tau/log.h"
#include "tau/memory/linear_allocator.h"
#include "tau/rhi/device.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

// any result but VK_SUCCESS is fatal: logs the call, its file:line and the result's name
#define VK_CHECK(x)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        const VkResult vk_check_result = (x);                                                                          \
        if (vk_check_result != VK_SUCCESS) { ::tau::renderer::vk_failed(#x, __FILE__, __LINE__, vk_check_result); }    \
    } while (0)

namespace tau::renderer
{
    [[noreturn]] TAU_ENGINE_API void vk_failed(const char* call, const char* file, i32 line, VkResult result);
    // VK_SUCCESS, VK_ERROR_OUT_OF_DEVICE_MEMORY, ...
    TAU_ENGINE_API const char* result_name(VkResult result);
} // namespace tau::renderer

struct SDL_Window;

// the GPU context: device, queues, pipeline cache, the frames in flight and their timeline
namespace tau::renderer
{
    struct queue_family_indices_t
    {
        // also presents
        std::optional<u32> graphics_family;
        // compute without graphics, kept for async compute
        std::optional<u32> compute_family;
        // uploads: a transfer-only family, else the compute family, else the graphics family's second queue
        std::optional<u32> transfer_family;
        u32 transfer_index = 0;
    };

    // one per frame in flight
    struct frame_slot_t
    {
        // the render timeline value its last submit signals
        u64 target_timeline_value = 0;
        VkCommandPool command_pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        // the upload acquires taken at submit (submit::graphics)
        VkCommandBuffer prologue = VK_NULL_HANDLE;
        VkSemaphore acquire_semaphore = VK_NULL_HANDLE;
        // reset when the slot is reused
        linear_allocator_t allocator;
    };

    struct context_t
    {
        VkInstance instance = VK_NULL_HANDLE;
        VkPhysicalDevice physical_device = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;
        // every pipeline is created through it
        VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
        VmaAllocator allocator = VK_NULL_HANDLE;

        // main thread only: frame and editor window submits, presents
        VkQueue graphics_queue = VK_NULL_HANDLE;
        // upload threads, behind transfer's lock
        VkQueue transfer_queue = VK_NULL_HANDLE;

        queue_family_indices_t queue_fam_indices;
        VkPhysicalDeviceProperties properties;
        device::device_caps_t caps;

        VkFormat depth_format = VK_FORMAT_UNDEFINED;
        // chosen at init from the window's surface, also when minimised; every swapchain and the pipelines that target
        // one use it; headless: B8G8R8A8_SRGB
        VkSurfaceFormatKHR surface_format = {VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
        // its UNORM twin, swapchain images and output targets also viewed as it: blending there is in sRGB space, as UI
        // colours expect; UNDEFINED for a window without VK_KHR_swapchain_mutable_format or an 8-bit sRGB surface
        VkFormat surface_gamma_format = VK_FORMAT_UNDEFINED;

        frame_slot_t frames[MAX_FRAMES_IN_FLIGHT];
        u32 cur_frame = 0;

        VkSemaphore timeline_semaphore = VK_NULL_HANDLE;
        // the newest value submitted; written by the main thread, read by any
        std::atomic<u64> timeline_value = 0;
    };

    TAU_ENGINE_API extern context_t ctx;

    struct bindless_limits_t
    {
        u32 max_samplers = MAX_SAMPLERS;
        u32 max_sampled_textures = MAX_SAMPLED_TEXTURES;
        u32 max_storage_images = MAX_STORAGE_TEXTURES;
        // grows from here
        u32 material_heap_size = 1024u * 1024u;
    };

    struct context_config_t
    {
        std::string app_name = "tau-engine";
        // + sync validation
        bool validation = false;
        // no surface / swapchain
        bool headless = false;
        // pipelines capture their compiler statistics, see measure::shader_stats
        bool shader_stats = false;
        // off: the fallback on any GPU
        bool ray_query = true;
        bool mesh_shader = true;
        std::vector<const char*> required_instance_exts;
        bindless_limits_t bindless_limits = {};
    };

    // device, bindless, material heap, transfer, surface format, frame slots, timeline, pipelines
    bool init_context(const context_config_t& config, SDL_Window* window);
    void shutdown_context();
    // after VK_ERROR_SURFACE_LOST_KHR, once the window's swapchain is destroyed; false: no surface
    bool recreate_surface();

    // until the timeline reaches value. A GPU fault can leave it unsignalled for ever: said after 5 s, ended after 30 s
    // as a lost device
    void wait_timeline(VkSemaphore timeline, u64 value);
    // until the GPU finished the slot's previous frame; once per frame
    void wait_for_frame();
    // after the frame's submit
    void advance_frame();

    // saves once pipeline creation went quiet
    void save_pipeline_cache_when_settled();
    // every pipeline creation reports here, so the cache knows there is something to save and the log can show the cost
    TAU_ENGINE_API void note_pipeline_created(f64 milliseconds);

    TAU_ENGINE_API VkDeviceAddress get_buffer_address(VkBuffer buffer);
} // namespace tau::renderer
