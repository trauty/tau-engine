#pragma once
#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace tau
{
    struct TAU_ENGINE_API texture_t
    {
        static constexpr std::string_view type_key = "texture";

        i32 width = 0;
        i32 height = 0;
        vec3 mean = {1.0f, 1.0f, 1.0f};

        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        u32_t bindless_id = renderer::BINDLESS_NULL_HANDLE;
        renderer::bindless_h bindless;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<texture_t>
    {
        static std::optional<texture_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void unload(texture_t& tex);
    };
} // namespace tau