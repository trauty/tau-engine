#pragma once

#include "tau/defines.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/vulkan.h"

#include <span>

// a sampled image filled once from CPU texels (lookup tables, noise tiles, LUT assets): one level, 2D or 3D, uploaded
// through the transfer queue, its sampled id in the shared binding
namespace tau::renderer::static_image
{
    struct desc_t
    {
        // the image's and view's debug name
        const char* name = nullptr;
        // the memory table's group; null: name
        const char* group = nullptr;
        // R8 / R8G8 / R8G8B8A8 UNORM or R16G16B16A16_SFLOAT
        VkFormat format = VK_FORMAT_UNDEFINED;
        // depth > 1: a 3D image
        VkExtent3D extent = {1, 1, 1};
    };

    struct image_t
    {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        bindless_h bindless;

        bool valid() const { return image != VK_NULL_HANDLE; }
        // sampled id (getTexture / getTexture3D); BINDLESS_NULL_HANDLE when invalid
        u32_t id() const { return bindless.index; }
    };

    // texels tightly packed, rows then slices; a wrong size, an unknown format or no memory: logged, invalid
    TAU_ENGINE_API image_t create(const desc_t& desc, std::span<const u8_t> texels);
    // retired once the frames in flight are done; an invalid image is fine
    TAU_ENGINE_API void destroy(image_t& image);
} // namespace tau::renderer::static_image
