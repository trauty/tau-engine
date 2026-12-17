#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/vulkan.h"

#include <vector>

// a window's swapchain as a value: the main window's (frame) and the editor's platform windows are instances; every
// swapchain uses ctx.surface_format; main thread only
namespace tau::renderer::swapchain
{
    enum class present_e : u8
    {
        // FIFO
        VSYNC,
        // IMMEDIATE, else MAILBOX, else FIFO: timing runs
        UNCAPPED,
        // MAILBOX, else IMMEDIATE, else FIFO: never waits for a vblank
        LATEST,
    };

    // an old swapchain after a rebuild: freed once the render timeline passed its value (its presents are behind it)
    struct retired_t
    {
        VkSwapchainKHR handle = VK_NULL_HANDLE;
        std::vector<VkImageView> views;
        std::vector<VkImageView> gamma_views;
        std::vector<VkSemaphore> release_semaphores;
        u64 value = 0;
    };

    struct swapchain_t
    {
        // not owned
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        present_e present = present_e::VSYNC;

        VkSwapchainKHR handle = VK_NULL_HANDLE;
        // physical, rotated with the surface
        VkExtent2D extent = {0, 0};
        // as the window sees it
        VkExtent2D logical_extent = {0, 0};
        VkSurfaceTransformFlagBitsKHR transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;

        std::vector<VkImage> images;
        std::vector<VkImageView> views;
        // as ctx.surface_gamma_format, the UI's; empty without one
        std::vector<VkImageView> gamma_views;
        // per image: signalled by the submit that draws it, waited by its present
        std::vector<VkSemaphore> release_semaphores;

        // a resize, a present mode change, SUBOPTIMAL or OUT_OF_DATE: build() once no image is held
        bool rebuild = false;
        std::vector<retired_t> retired;
    };

    // 8-bit sRGB with SRGB_NONLINEAR, else the first (logged); {} without formats
    TAU_ENGINE_API VkSurfaceFormatKHR choose_format(VkSurfaceKHR surface);
    TAU_ENGINE_API bool supports(VkSurfaceKHR surface, VkSurfaceFormatKHR format);
    // an 8-bit sRGB format's UNORM twin where the device views swapchains as it, else UNDEFINED
    VkFormat gamma_format(VkFormat format);

    // at the surface's extent, window_extent where the surface leaves it to the swapchain; the old one retired;
    // false: no surface or a zero extent (minimised), nothing changed and rebuild kept
    TAU_ENGINE_API bool build(swapchain_t& sc, VkExtent2D window_extent);
    // waits for the graphics queue (fences and the timeline miss presents), then frees it and its retired ones; before
    // the surface and its window go; the surface and present mode stay
    TAU_ENGINE_API void destroy(swapchain_t& sc);

    // SUBOPTIMAL: acquired (signal pending), present it, rebuild after; OUT_OF_DATE without a swapchain; both set
    // rebuild
    TAU_ENGINE_API VkResult acquire(swapchain_t& sc, VkSemaphore signal, u32* index);
    // waits on the image's release semaphore; SUBOPTIMAL / OUT_OF_DATE set rebuild
    TAU_ENGINE_API VkResult present(swapchain_t& sc, u32 index);

    // colour views are pre multiplied by it
    mat4 pre_rotation(const swapchain_t& sc);
} // namespace tau::renderer::swapchain
