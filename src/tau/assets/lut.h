#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/rhi/static_image.h"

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
        // read through getTexture3D(image.id())
        renderer::static_image::image_t image;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<lut_t>
    {
        static std::optional<lut_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void unload(lut_t& lut);
    };
} // namespace tau
