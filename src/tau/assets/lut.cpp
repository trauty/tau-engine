#include "lut.h"

#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"

#include <cstring>
#include <ktx.h>

namespace tau
{
    std::optional<lut_t> asset_loader_t<lut_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        ktxTexture2* k = nullptr;
        if (ktxTexture_CreateFromMemory(bytes.data(), bytes.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
                                        reinterpret_cast<ktxTexture**>(&k)) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("LUT", "Invalid LUT: {}", path);
            return std::nullopt;
        }
        const u32_t side = k->baseWidth;
        if (k->numDimensions != 3 || k->vkFormat != VK_FORMAT_R16G16B16A16_SFLOAT || k->baseHeight != side ||
            k->baseDepth != side || k->numLevels != 1)
        {
            TAU_LOG_ERROR("LUT", "{}: not a cooked LUT (RGBA16F, N^3, one level)", path);
            ktxTexture_Destroy(ktxTexture(k));
            return std::nullopt;
        }

        const VkDeviceSize size = ktxTexture_GetDataSize(ktxTexture(k));
        const renderer::transfer::staging_t staging = renderer::transfer::stage(size);
        if (!staging.data)
        {
            TAU_LOG_ERROR("LUT", "No staging memory for {}", path);
            ktxTexture_Destroy(ktxTexture(k));
            return std::nullopt;
        }
        std::memcpy(staging.data, ktxTexture_GetData(ktxTexture(k)), size);
        ktxTexture_Destroy(ktxTexture(k));

        lut_t lut;
        lut.size = side;
        const VkImageCreateInfo image_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_3D,
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .extent = {side, side, side},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
        if (vmaCreateImage(renderer::ctx.allocator, &image_info, &alloc, &lut.image, &lut.allocation, nullptr) !=
            VK_SUCCESS)
        {
            TAU_LOG_ERROR("LUT", "Failed to allocate GPU memory for {}", path);
            renderer::transfer::discard(staging);
            return std::nullopt;
        }
        renderer::device::name_allocation(lut.allocation, "luts");
        renderer::device::name(lut.image, VK_OBJECT_TYPE_IMAGE, path.c_str());

        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkImageViewCreateInfo view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = lut.image,
            .viewType = VK_IMAGE_VIEW_TYPE_3D,
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .subresourceRange = range,
        };
        if (vkCreateImageView(renderer::ctx.device, &view_info, nullptr, &lut.view) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("LUT", "Failed to create the view of {}", path);
            vmaDestroyImage(renderer::ctx.allocator, lut.image, lut.allocation);
            renderer::transfer::discard(staging);
            return std::nullopt;
        }
        renderer::device::name(lut.view, VK_OBJECT_TYPE_IMAGE_VIEW, path.c_str());

        const VkBufferImageCopy region = {
            .bufferOffset = staging.offset,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {side, side, side},
        };
        renderer::transfer::upload_image(staging, lut.image, range, &region, 1);

        lut.bindless = renderer::bindless::add_sampled(lut.view);
        lut.id = lut.bindless.index;
        return lut;
    }

    void asset_loader_t<lut_t>::unload(lut_t& lut)
    {
        if (lut.image == VK_NULL_HANDLE) { return; }
        renderer::deletion::retire(renderer::deletion::image(lut.image, lut.allocation, lut.view));
        renderer::bindless::remove(lut.bindless);
    }
} // namespace tau
