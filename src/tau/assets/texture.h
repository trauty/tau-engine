#pragma once
#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace tau
{
    // what a texture that failed to load is drawn with instead
    inline constexpr const char* FALLBACK_TEXTURE_PATH = "engine://assets/textures/fallback_tex.png";

    struct TAU_ENGINE_API texture_t
    {
        static constexpr std::string_view type_key = "texture";

        i32 width = 0;
        i32 height = 0;
        vec3 mean = {1.0f, 1.0f, 1.0f};

        VkImage image = VK_NULL_HANDLE;
        // a cube: its +X face, as every 2D reader sees it
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        u32 bindless_id = renderer::BINDLESS_NONE;
        renderer::bindless_h bindless;

        // an HDRI: six faces (+X, -X, +Y, -Y, +Z, -Z), sampled through cube_id
        bool cube = false;
        u32 mips = 1;
        // a roughness map whose levels hold the bumps its normal map loses (texture_import_t::normal_map)
        bool baked_normals = false;
        VkImageView cube_view = VK_NULL_HANDLE;
        renderer::bindless_h cube_bindless;
        u32 cube_id = renderer::BINDLESS_NONE;
        // the other faces' 2D views (previews), [0] is view
        std::array<VkImageView, 6> face_views = {};
        std::array<renderer::bindless_h, 6> face_bindless = {};
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<texture_t>
    {
        static std::optional<texture_t> load(const std::string& path, std::span<const u8> bytes);
        static void unload(texture_t& tex);
    };
} // namespace tau