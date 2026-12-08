#include "static_image.h"

#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"

#include <cstring>

namespace tau::renderer::static_image
{
    namespace
    {
        u32_t texel_size(VkFormat format)
        {
            switch (format)
            {
            case VK_FORMAT_R8_UNORM: return 1;
            case VK_FORMAT_R8G8_UNORM: return 2;
            case VK_FORMAT_R8G8B8A8_UNORM: return 4;
            case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
            default: return 0;
            }
        }
    } // namespace

    image_t create(const desc_t& desc, std::span<const u8_t> texels)
    {
        const char* name = desc.name ? desc.name : "static image";
        const u32_t texel = texel_size(desc.format);
        const VkDeviceSize bytes = VkDeviceSize(desc.extent.width) * desc.extent.height * desc.extent.depth * texel;
        if (texel == 0 || bytes == 0 || texels.size() != bytes)
        {
            TAU_LOG_ERROR("RENDERER", "{}: {} bytes of texels for {}x{}x{} of format {}", name, texels.size(),
                          desc.extent.width, desc.extent.height, desc.extent.depth, static_cast<i32>(desc.format));
            return {};
        }

        const transfer::staging_t staging = transfer::stage(bytes);
        if (!staging.data)
        {
            TAU_LOG_ERROR("RENDERER", "{}: no staging memory", name);
            return {};
        }
        std::memcpy(staging.data, texels.data(), bytes);

        const bool volume = desc.extent.depth > 1;
        const VkImageCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
            .format = desc.format,
            .extent = desc.extent,
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
        image_t out;
        if (vmaCreateImage(ctx.allocator, &info, &alloc, &out.image, &out.allocation, nullptr) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("RENDERER", "{}: no GPU memory", name);
            transfer::discard(staging);
            return {};
        }
        device::name_allocation(out.allocation, desc.group ? desc.group : name);
        device::name(out.image, VK_OBJECT_TYPE_IMAGE, name);

        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkImageViewCreateInfo view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = out.image,
            .viewType = volume ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D,
            .format = desc.format,
            .subresourceRange = range,
        };
        if (vkCreateImageView(ctx.device, &view_info, nullptr, &out.view) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("RENDERER", "{}: no image view", name);
            vmaDestroyImage(ctx.allocator, out.image, out.allocation);
            transfer::discard(staging);
            return {};
        }
        device::name(out.view, VK_OBJECT_TYPE_IMAGE_VIEW, name);

        const VkBufferImageCopy region = {
            .bufferOffset = staging.offset,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = desc.extent,
        };
        // engine images are used by the next frame
        transfer::wait(transfer::upload_image(staging, out.image, range, &region, 1));
        out.bindless = bindless::add_sampled(out.view);
        return out;
    }

    void destroy(image_t& image)
    {
        if (image.valid())
        {
            deletion::retire(deletion::image(image.image, image.allocation, image.view));
            bindless::remove(image.bindless);
        }
        image = {};
    }
} // namespace tau::renderer::static_image
