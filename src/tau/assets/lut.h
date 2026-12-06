#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace tau
{
    // a colour lookup (.cube): an RGBA16F 3D texture over [0, 1]^3 of sRGB-encoded colour, red along x; a view
    // profile's grade (final_pass.slang)
    struct TAU_ENGINE_API lut_t
    {
        static constexpr std::string_view type_key = "lut";

        // texels per side
        u32_t size = 0;
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        renderer::bindless_h bindless;
        // sampled id, read through getTexture3D
        u32_t id = renderer::BINDLESS_NULL_HANDLE;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<lut_t>
    {
        static std::optional<lut_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void unload(lut_t& lut);
    };
} // namespace tau
