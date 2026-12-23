#pragma once

#include "tau/defines.h"
#include "tau/rhi/pipelines.h"

#include <span>
#include <string_view>
#include <vector>

// the emitters' steps of Pixel: every sprite is in one sorted draw, so one shader has them all and picks by the
// emitter. The cooker makes it of a project's effects; without such steps, or while none plays, the engine's own draws
namespace tau::particles::detail
{
    // beside the node library
    inline constexpr std::string_view PIXELS_FILE = "pixels.taupixels";

    // the shader's entries (tau_particle_entries.slangh)
    inline constexpr std::string_view DRAW_OVER = "fs_particle";
    inline constexpr std::string_view DRAW_MASKED = "fs_particle_masked";
    inline constexpr std::string_view DRAW_FRONT = "fs_particle_front";

    struct pixel_set_t
    {
        // the shader (draw_path), 0: no effect has such steps
        u64 draw = 0;
        // plan_t::pixel, at their place in the shader
        std::vector<u64> pixels;

        bool operator==(const pixel_set_t&) const = default;
    };
    TAU_ENGINE_API std::vector<u8> write_pixels(const pixel_set_t& set);
    TAU_ENGINE_API bool read_pixels(std::span<const u8> bytes, pixel_set_t& out);

    // main thread from here on. The set particles::load() read draws once its pipelines are built, until then the last
    // one does
    void update_pixels();
    // in the shader that draws, NONE: not (yet)
    inline constexpr u32 NO_PLACE = UINT32_MAX;
    u32 pixel_place(u64 pixel);
    // in the set that was read last: it draws, or will
    TAU_ENGINE_API bool is_cooked(u64 pixel);

    struct pixel_pipelines_t
    {
        renderer::pipelines::pipeline_h over;
        renderer::pipelines::pipeline_h masked;
        renderer::pipelines::pipeline_h front;
    };
    const pixel_pipelines_t& pixel_pipelines();

    // until its pipelines are built again
    void clear_pixels();
} // namespace tau::particles::detail
