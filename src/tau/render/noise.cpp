#include "noise.h"

#include "tau/log.h"
#include "tau/render/blue_noise_data.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"

namespace tau::renderer::noise
{
    namespace
    {
        VkImage g_image = VK_NULL_HANDLE;
        VmaAllocation g_allocation = VK_NULL_HANDLE;
        VkImageView g_view = VK_NULL_HANDLE;
        bindless_h g_bindless;
    } // namespace

    // RGBA8 UNORM: the shader reads back the stored bytes exactly
    void init()
    {
        constexpr u32_t N = TAU_BLUE_NOISE_SIZE;
        constexpr VkDeviceSize BYTES = VkDeviceSize(N) * N * 4;
        const transfer::staging_t staging = transfer::stage(BYTES);
        if (!staging.data)
        {
            TAU_LOG_ERROR("RENDERER", "No staging memory for the blue-noise tile: screen noise reads zero");
            return;
        }
        u8_t* texels = reinterpret_cast<u8_t*>(staging.data);
        for (u32_t i = 0; i < N * N; ++i)
        {
            texels[i * 4 + 0] = blue_noise_data::DATA[i * 2 + 0];
            texels[i * 4 + 1] = blue_noise_data::DATA[i * 2 + 1];
            texels[i * 4 + 2] = 0;
            texels[i * 4 + 3] = 0;
        }

        const VkImageCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {N, N, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
        VK_CHECK(vmaCreateImage(ctx.allocator, &info, &alloc, &g_image, &g_allocation, nullptr));
        device::name_allocation(g_allocation, "Blue noise");
        device::name(g_image, VK_OBJECT_TYPE_IMAGE, "Blue noise");
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkImageViewCreateInfo view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = g_image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = info.format,
            .subresourceRange = range,
        };
        VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &g_view));

        const VkBufferImageCopy region = {
            .bufferOffset = staging.offset,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = info.extent,
        };
        transfer::upload_image(staging, g_image, range, &region, 1);
        g_bindless = bindless::add_sampled(g_view);
    }

    void shutdown()
    {
        if (g_image != VK_NULL_HANDLE)
        {
            deletion::retire(deletion::image(g_image, g_allocation, g_view));
            bindless::remove(g_bindless);
        }
        g_image = VK_NULL_HANDLE;
        g_allocation = VK_NULL_HANDLE;
        g_view = VK_NULL_HANDLE;
        g_bindless = {};
    }

    u32_t blue_noise() { return g_bindless.index; }
} // namespace tau::renderer::noise
