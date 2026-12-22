#include "swapchain.h"

#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"

#include <algorithm>

namespace tau::renderer::swapchain
{
    namespace
    {
        std::vector<VkSurfaceFormatKHR> surface_formats(VkSurfaceKHR surface)
        {
            u32 count = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical_device, surface, &count, nullptr);
            std::vector<VkSurfaceFormatKHR> formats(count);
            vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical_device, surface, &count, formats.data());
            return formats;
        }

        VkPresentModeKHR select_present_mode(VkSurfaceKHR surface, present_e present)
        {
            if (present == present_e::VSYNC) { return VK_PRESENT_MODE_FIFO_KHR; }

            u32 count = 0;
            vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical_device, surface, &count, nullptr);
            std::vector<VkPresentModeKHR> modes(count);
            vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical_device, surface, &count, modes.data());

            const bool uncapped = present == present_e::UNCAPPED;
            const VkPresentModeKHR order[2] = {
                uncapped ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_MAILBOX_KHR,
                uncapped ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR,
            };
            for (const VkPresentModeKHR wanted : order)
            {
                if (std::ranges::find(modes, wanted) == modes.end()) { continue; }
                if (uncapped)
                {
                    TAU_LOG_INFO("VULKAN", "Uncapped present mode: {}",
                                 wanted == VK_PRESENT_MODE_IMMEDIATE_KHR ? "IMMEDIATE" : "MAILBOX");
                }
                return wanted;
            }
            if (uncapped) { TAU_LOG_WARN("VULKAN", "No uncapped present mode, staying with vsync"); }
            return VK_PRESENT_MODE_FIFO_KHR;
        }

        void free_retired(retired_t& r)
        {
            for (VkImageView view : r.views) { vkDestroyImageView(ctx.device, view, nullptr); }
            for (VkImageView view : r.gamma_views) { vkDestroyImageView(ctx.device, view, nullptr); }
            for (VkSemaphore sem : r.release_semaphores) { vkDestroySemaphore(ctx.device, sem, nullptr); }
            if (r.handle != VK_NULL_HANDLE) { vkDestroySwapchainKHR(ctx.device, r.handle, nullptr); }
        }

        void collect(swapchain_t& sc)
        {
            if (sc.retired.empty()) { return; }
            u64 done = 0;
            vkGetSemaphoreCounterValue(ctx.device, ctx.timeline_semaphore, &done);
            // FIFO: values only grow
            size_t freed = 0;
            while (freed < sc.retired.size() && sc.retired[freed].value <= done) { free_retired(sc.retired[freed++]); }
            sc.retired.erase(sc.retired.begin(), sc.retired.begin() + static_cast<std::ptrdiff_t>(freed));
        }
    } // namespace

    VkFormat gamma_format(VkFormat format)
    {
        if (!ctx.caps.headless && !ctx.caps.swapchain_mutable_format) { return VK_FORMAT_UNDEFINED; }
        switch (format)
        {
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }

    VkSurfaceFormatKHR choose_format(VkSurfaceKHR surface)
    {
        const std::vector<VkSurfaceFormatKHR> formats = surface_formats(surface);
        if (formats.empty()) { return {}; }

        // the output pass writes linear values for the target's encode
        for (const VkSurfaceFormatKHR& f : formats)
        {
            const bool srgb = f.format == VK_FORMAT_R8G8B8A8_SRGB || f.format == VK_FORMAT_B8G8R8A8_SRGB ||
                              f.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
            if (srgb && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { return f; }
        }
        TAU_LOG_ERROR("VULKAN", "No 8-bit sRGB surface format, using format {}: the output is encoded twice",
                      static_cast<i32>(formats[0].format));
        return formats[0];
    }

    bool supports(VkSurfaceKHR surface, VkSurfaceFormatKHR format)
    {
        return std::ranges::any_of(surface_formats(surface), [&](const VkSurfaceFormatKHR& f)
                                   { return f.format == format.format && f.colorSpace == format.colorSpace; });
    }

    bool build(swapchain_t& sc, VkExtent2D window_extent)
    {
        if (sc.surface == VK_NULL_HANDLE) { return false; }
        collect(sc);

        VkSurfaceCapabilitiesKHR caps;
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physical_device, sc.surface, &caps);

        // the surface leaves the extent to the swapchain (Wayland): the window's
        const bool from_window = caps.currentExtent.width == UINT32_MAX;
        const VkExtent2D wanted = from_window ? window_extent : caps.currentExtent;
        if (wanted.width == 0 || wanted.height == 0)
        {
            sc.rebuild = true;
            return false;
        }
        const VkExtent2D logical_extent = {
            std::clamp(wanted.width, caps.minImageExtent.width, caps.maxImageExtent.width),
            std::clamp(wanted.height, caps.minImageExtent.height, caps.maxImageExtent.height),
        };

        VkExtent2D physical_extent = logical_extent;
        if (caps.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR))
        {
            physical_extent = {logical_extent.height, logical_extent.width};
        }

        const VkPresentModeKHR present_mode = select_present_mode(sc.surface, sc.present);

        // mailbox needs a third image to never wait
        u32 image_count = std::max(caps.minImageCount + 1, present_mode == VK_PRESENT_MODE_MAILBOX_KHR ? 3u : 0u);
        if (caps.maxImageCount > 0) { image_count = std::min(image_count, caps.maxImageCount); }

        // opaque first: a pass writing alpha below 1 must not make the window translucent
        VkCompositeAlphaFlagBitsKHR composite = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        for (const VkCompositeAlphaFlagBitsKHR c :
             {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
              VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
        {
            if (caps.supportedCompositeAlpha & c)
            {
                composite = c;
                break;
            }
        }

        // the UI's view beside the sRGB one
        const bool gamma = ctx.surface_gamma_format != VK_FORMAT_UNDEFINED;
        const VkFormat view_formats[] = {ctx.surface_format.format, ctx.surface_gamma_format};
        const VkImageFormatListCreateInfo format_list = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = 2,
            .pViewFormats = view_formats,
        };
        const VkSwapchainCreateInfoKHR info = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .pNext = gamma ? &format_list : nullptr,
            .flags = gamma ? VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR : 0u,
            .surface = sc.surface,
            .minImageCount = image_count,
            .imageFormat = ctx.surface_format.format,
            .imageColorSpace = ctx.surface_format.colorSpace,
            .imageExtent = physical_extent,
            .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform = caps.currentTransform,
            .compositeAlpha = composite,
            .presentMode = present_mode,
            .clipped = true,
            .oldSwapchain = sc.handle,
        };
        VkSwapchainKHR handle = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSwapchainKHR(ctx.device, &info, nullptr, &handle));

        if (sc.handle != VK_NULL_HANDLE)
        {
            sc.retired.push_back({
                .handle = sc.handle,
                .views = std::move(sc.views),
                .gamma_views = std::move(sc.gamma_views),
                .release_semaphores = std::move(sc.release_semaphores),
                .value = deletion::render_value(),
            });
        }
        sc.handle = handle;
        sc.extent = physical_extent;
        sc.logical_extent = logical_extent;
        sc.transform = caps.currentTransform;
        sc.rebuild = false;

        u32 count = 0;
        VK_CHECK(vkGetSwapchainImagesKHR(ctx.device, sc.handle, &count, nullptr));
        sc.images.resize(count);
        VK_CHECK(vkGetSwapchainImagesKHR(ctx.device, sc.handle, &count, sc.images.data()));

        sc.views.assign(count, VK_NULL_HANDLE);
        sc.gamma_views.assign(gamma ? count : 0u, VK_NULL_HANDLE);
        sc.release_semaphores.assign(count, VK_NULL_HANDLE);
        for (u32 i = 0; i < count; i++)
        {
            device::name(sc.images[i], VK_OBJECT_TYPE_IMAGE, "Swapchain");

            const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = sc.images[i],
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = ctx.surface_format.format,
                .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                     .baseMipLevel = 0,
                                     .levelCount = 1,
                                     .baseArrayLayer = 0,
                                     .layerCount = 1},
            };
            VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &sc.views[i]));
            if (gamma)
            {
                VkImageViewCreateInfo gamma_info = view_info;
                gamma_info.format = ctx.surface_gamma_format;
                VK_CHECK(vkCreateImageView(ctx.device, &gamma_info, nullptr, &sc.gamma_views[i]));
            }

            const VkSemaphoreCreateInfo sem_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VK_CHECK(vkCreateSemaphore(ctx.device, &sem_info, nullptr, &sc.release_semaphores[i]));
        }
        return true;
    }

    void destroy(swapchain_t& sc)
    {
        if (sc.handle == VK_NULL_HANDLE && sc.retired.empty()) { return; }
        // the graphics queue is the main thread's, uploads run on their own: no device wait
        vkQueueWaitIdle(ctx.graphics_queue);

        for (retired_t& r : sc.retired) { free_retired(r); }
        sc.retired.clear();
        retired_t current = {.handle = sc.handle,
                             .views = std::move(sc.views),
                             .gamma_views = std::move(sc.gamma_views),
                             .release_semaphores = std::move(sc.release_semaphores)};
        free_retired(current);

        sc.handle = VK_NULL_HANDLE;
        sc.views.clear();
        sc.gamma_views.clear();
        sc.release_semaphores.clear();
        sc.images.clear();
        sc.extent = {0, 0};
        sc.logical_extent = {0, 0};
        sc.rebuild = false;
    }

    VkResult acquire(swapchain_t& sc, VkSemaphore signal, u32* index)
    {
        collect(sc);
        if (sc.handle == VK_NULL_HANDLE)
        {
            sc.rebuild = true;
            return VK_ERROR_OUT_OF_DATE_KHR;
        }
        const VkResult res = vkAcquireNextImageKHR(ctx.device, sc.handle, UINT64_MAX, signal, VK_NULL_HANDLE, index);
        if (res == VK_SUBOPTIMAL_KHR || res == VK_ERROR_OUT_OF_DATE_KHR) { sc.rebuild = true; }
        return res;
    }

    VkResult present(swapchain_t& sc, u32 index)
    {
        const VkPresentInfoKHR info = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &sc.release_semaphores[index],
            .swapchainCount = 1,
            .pSwapchains = &sc.handle,
            .pImageIndices = &index,
        };
        const VkResult res = vkQueuePresentKHR(ctx.graphics_queue, &info);
        if (res == VK_SUBOPTIMAL_KHR || res == VK_ERROR_OUT_OF_DATE_KHR) { sc.rebuild = true; }
        return res;
    }

    mat4 pre_rotation(const swapchain_t& sc)
    {
        if (sc.transform & VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR) { return rotate_z({}, radians(90.0f)); }
        if (sc.transform & VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR) { return rotate_z({}, radians(180.0f)); }
        if (sc.transform & VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) { return rotate_z({}, radians(270.0f)); }
        return {};
    }
} // namespace tau::renderer::swapchain
