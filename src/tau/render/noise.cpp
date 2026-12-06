#include "noise.h"

#include "tau/log.h"
#include "tau/render/blue_noise_data.h"
#include "tau/rhi/static_image.h"

namespace tau::renderer::noise
{
    namespace { static_image::image_t g_tile; } // namespace

    // RG8 UNORM: the shader reads back the stored bytes exactly
    void init()
    {
        constexpr u32_t N = TAU_BLUE_NOISE_SIZE;
        g_tile = static_image::create(
            {
                .name = "Blue noise", .format = VK_FORMAT_R8G8_UNORM, .extent = {N, N, 1}
        },
            blue_noise_data::DATA);
        if (!g_tile.valid()) { TAU_LOG_ERROR("RENDERER", "No blue-noise tile: screen noise reads zero"); }
    }

    void shutdown() { static_image::destroy(g_tile); }

    u32_t blue_noise() { return g_tile.id(); }
} // namespace tau::renderer::noise
