#include "texture.h"

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/log.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/transfer.h"
#include "tau/rhi/vulkan.h"
#include "vulkan/vulkan_core.h"

#include <KHR/khr_df.h>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <ktx.h>
#include <mutex>
#include <optional>
#include <stb/stb_image.h>
#include <utility>
#include <vector>

namespace tau
{
    namespace
    {
        // Basis with x in the colour and y in the alpha, as the cooker writes normal maps; a .ktx2 from elsewhere may
        // hold three channels in the colour
        bool is_two_channel(const ktxTexture2* tex)
        {
            const u32* block = tex->pDfd + 1;
            const u32 channel = KHR_DFDSVAL(block, 0, CHANNELID);
            return KHR_DFDVAL(block, MODEL) == KHR_DF_MODEL_ETC1S
                       ? channel == KHR_DF_CHANNEL_ETC1S_RRR
                       : channel == KHR_DF_CHANNEL_UASTC_RRRG || channel == KHR_DF_CHANNEL_UASTC_RG;
        }
    } // namespace

    std::optional<texture_t> asset_loader_t<texture_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        // libktx decodes into its own memory, then one copy into the staging ring: zstd reads back what it wrote,
        // the ring is write-combined
        ktxTexture2* k_tex;
        if (ktxTexture_CreateFromMemory(bytes.data(), bytes.size(), KTX_TEXTURE_CREATE_NO_FLAGS,
                                        (ktxTexture**)&k_tex) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("TEXTURE", "Invalid texture: {}", path);
            return std::nullopt;
        }

        if (ktxTexture_LoadImageData(ktxTexture(k_tex), nullptr, 0) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("TEXTURE", "Failed to read the image data of: {}", path);
            ktxTexture_Destroy(ktxTexture(k_tex));
            return std::nullopt;
        }

        if (ktxTexture2_NeedsTranscoding(k_tex))
        {
            char* tau_type = nullptr;
            u32 tau_type_len = 0;
            ktxHashList_FindValue(&k_tex->kvDataHead, "tau_tex_type", &tau_type_len, (void**)&tau_type);
            std::string type_str = tau_type ? std::string(tau_type) : "color";

            char* channels = nullptr;
            ktx_uint32_t chan_len = 0;
            ktxHashList_FindValue(&k_tex->kvDataHead, "tau_tex_channels", &chan_len, (void**)&channels);
            i32 num_channels = channels ? std::stoi(channels) : 4;

            ktx_transcode_fmt_e target_format = KTX_TTF_BC7_RGBA;

            if (type_str == "normal")
            {
                if (is_two_channel(k_tex)) { target_format = KTX_TTF_BC5_RG; }
            }
            else if (type_str == "data")
            {
                if (num_channels == 1) { target_format = KTX_TTF_BC4_R; }
            }

            if (ktxTexture2_TranscodeBasis(k_tex, target_format, 0) != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE", "Failed to transcode ktx texture: {}", path);
                ktxTexture_Destroy(ktxTexture(k_tex));
                return std::nullopt;
            }
        }

        const VkDeviceSize data_size = ktxTexture_GetDataSize(ktxTexture(k_tex));
        renderer::transfer::staging_t staging = renderer::transfer::stage(data_size);
        if (staging.data) { std::memcpy(staging.data, ktxTexture_GetData(ktxTexture(k_tex)), data_size); }

        if (!staging.data)
        {
            TAU_LOG_ERROR("TEXTURE", "Failed to allocate staging memory for texture: {}", path);
            ktxTexture_Destroy(ktxTexture(k_tex));
            return std::nullopt;
        }

        texture_t tex;
        tex.width = k_tex->baseWidth;
        tex.height = k_tex->baseHeight;
        {
            char* mean = nullptr;
            u32 mean_len = 0;
            if (ktxHashList_FindValue(&k_tex->kvDataHead, "tau_tex_mean", &mean_len, (void**)&mean) == KTX_SUCCESS &&
                mean && mean_len > 0)
            {
                const char* at = mean;
                const char* end = mean + mean_len;
                for (i32 c = 0; c < 3 && at < end; c++)
                {
                    while (at < end && *at == ' ') { at++; }
                    at = std::from_chars(at, end, tex.mean[c]).ptr;
                }
            }
        }

        VkFormat format = (VkFormat)k_tex->vkFormat;
        tex.cube = k_tex->numFaces == 6;
        tex.mips = k_tex->numLevels;
        {
            char* baked = nullptr;
            u32 baked_len = 0;
            tex.baked_normals = ktxHashList_FindValue(&k_tex->kvDataHead, "tau_tex_baked_normals", &baked_len,
                                                      (void**)&baked) == KTX_SUCCESS;
        }
        const u32 layers = tex.cube ? 6u : 1u;

        VkImageCreateInfo image_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .flags = tex.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {static_cast<u32>(tex.width), static_cast<u32>(tex.height), 1},
            .mipLevels = k_tex->numLevels,
            .arrayLayers = layers,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };

        VmaAllocationCreateInfo img_alloc_info = {.usage = VMA_MEMORY_USAGE_AUTO};
        if (renderer::device::create_image(image_info, img_alloc_info,
                                           {renderer::device::memory_category::TEXTURES, "textures"}, tex.image,
                                           tex.allocation) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("TEXTURE", "Failed to allocate GPU memory for texture: {}", path);
            ktxTexture_Destroy(ktxTexture(k_tex));
            return std::nullopt;
        }

        const auto make_view = [&](VkImageViewType type, u32 first_layer, u32 layer_count)
        {
            const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = tex.image,
                .viewType = type,
                .format = format,
                // a grey file's single channel in all three, as it reads uncompressed
                .components = format == VK_FORMAT_BC4_UNORM_BLOCK
                                  ? VkComponentMapping{VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                                       VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE}
                                  : VkComponentMapping{},
                .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                     .baseMipLevel = 0,
                                     .levelCount = k_tex->numLevels,
                                     .baseArrayLayer = first_layer,
                                     .layerCount = layer_count},
            };
            VkImageView view = VK_NULL_HANDLE;
            if (vkCreateImageView(renderer::ctx.device, &view_info, nullptr, &view) != VK_SUCCESS)
            {
                return VkImageView(VK_NULL_HANDLE);
            }
            renderer::device::name(view, VK_OBJECT_TYPE_IMAGE_VIEW, path.c_str());
            return view;
        };

        bool views_ok = true;
        for (u32 face = 0; face < layers; face++)
        {
            tex.face_views[face] = make_view(VK_IMAGE_VIEW_TYPE_2D, face, 1);
            views_ok = views_ok && tex.face_views[face] != VK_NULL_HANDLE;
        }
        if (tex.cube)
        {
            tex.cube_view = make_view(VK_IMAGE_VIEW_TYPE_CUBE, 0, 6);
            views_ok = views_ok && tex.cube_view != VK_NULL_HANDLE;
        }
        if (!views_ok)
        {
            TAU_LOG_ERROR("TEXTURE", "Failed to create image view for texture: {}", path);
            for (VkImageView v : tex.face_views)
            {
                if (v != VK_NULL_HANDLE) { vkDestroyImageView(renderer::ctx.device, v, nullptr); }
            }
            if (tex.cube_view != VK_NULL_HANDLE) { vkDestroyImageView(renderer::ctx.device, tex.cube_view, nullptr); }
            renderer::device::destroy_image(tex.image, tex.allocation);
            ktxTexture_Destroy(ktxTexture(k_tex));
            return std::nullopt;
        }
        tex.view = tex.face_views[0];
        renderer::device::name(tex.image, VK_OBJECT_TYPE_IMAGE, path.c_str());

        std::vector<VkBufferImageCopy> copy_regions;
        for (u32 mip = 0; mip < k_tex->numLevels; mip++)
        {
            for (u32 face = 0; face < layers; face++)
            {
                ktx_size_t offset;
                if (ktxTexture_GetImageOffset(ktxTexture(k_tex), mip, 0, face, &offset) != KTX_SUCCESS) { continue; }

                VkBufferImageCopy region = {
                    .bufferOffset = staging.offset + offset,
                    .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                         .mipLevel = mip,
                                         .baseArrayLayer = face,
                                         .layerCount = 1},
                    .imageExtent = {.width = std::max(1u, k_tex->baseWidth >> mip),
                                         .height = std::max(1u, k_tex->baseHeight >> mip),
                                         .depth = 1}
                };

                copy_regions.push_back(region);
            }
        }

        const VkImageSubresourceRange range = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                               .baseMipLevel = 0,
                                               .levelCount = k_tex->numLevels,
                                               .baseArrayLayer = 0,
                                               .layerCount = layers};
        // READY once copied: nothing samples it before its acquire
        assets::await_upload(renderer::transfer::upload_image(std::move(staging), tex.image, range, copy_regions.data(),
                                                              static_cast<u32>(copy_regions.size())));

        for (u32 face = 0; face < layers; face++)
        {
            tex.face_bindless[face] = renderer::bindless::add_sampled(tex.face_views[face]);
        }
        tex.bindless = tex.face_bindless[0];
        tex.bindless_id = tex.bindless.index;
        if (tex.cube)
        {
            tex.cube_bindless = renderer::bindless::add_sampled(tex.cube_view);
            tex.cube_id = tex.cube_bindless.index;
        }

        ktxTexture_Destroy(ktxTexture(k_tex));

        return tex;
    }

    void asset_loader_t<texture_t>::unload(texture_t& tex)
    {
        if (tex.image == VK_NULL_HANDLE) { return; }

        renderer::deletion::retire(renderer::deletion::image(tex.image, tex.allocation, tex.view));
        renderer::bindless::remove(tex.bindless);
        for (u32 face = 1; face < 6; face++)
        {
            if (tex.face_views[face] == VK_NULL_HANDLE) { continue; }
            renderer::deletion::retire(renderer::deletion::view(tex.face_views[face]));
            renderer::bindless::remove(tex.face_bindless[face]);
        }
        if (tex.cube_view != VK_NULL_HANDLE)
        {
            renderer::deletion::retire(renderer::deletion::view(tex.cube_view));
            renderer::bindless::remove(tex.cube_bindless);
        }
    }
} // namespace tau
