#include "lut.h"

#include "tau/log.h"
#include "tau/rhi/device.h"

#include <ktx.h>

namespace tau
{
    std::optional<lut_t> asset_loader_t<lut_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        ktxTexture2* k = nullptr;
        if (ktxTexture_CreateFromMemory(bytes.data(), bytes.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
                                        reinterpret_cast<ktxTexture**>(&k)) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("LUT", "Invalid LUT: {}", path);
            return std::nullopt;
        }
        const u32 side = k->baseWidth;
        if (k->numDimensions != 3 || k->vkFormat != VK_FORMAT_R16G16B16A16_SFLOAT || k->baseHeight != side ||
            k->baseDepth != side || k->numLevels != 1)
        {
            TAU_LOG_ERROR("LUT", "{}: not a cooked LUT (RGBA16F, N^3, one level)", path);
            ktxTexture_Destroy(ktxTexture(k));
            return std::nullopt;
        }

        lut_t lut;
        lut.size = side;
        const std::span<const u8> texels(ktxTexture_GetData(ktxTexture(k)), ktxTexture_GetDataSize(ktxTexture(k)));
        lut.image = renderer::static_image::create(
            {
                .name = path.c_str(),
                .category = renderer::device::memory_category::TEXTURES,
                .group = "luts",
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .extent = {side, side, side}
        },
            texels);
        ktxTexture_Destroy(ktxTexture(k));
        if (!lut.image.valid())
        {
            TAU_LOG_ERROR("LUT", "{}: not uploaded", path);
            return std::nullopt;
        }
        return lut;
    }

    void asset_loader_t<lut_t>::unload(lut_t& lut) { renderer::static_image::destroy(lut.image); }
} // namespace tau
