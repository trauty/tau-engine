#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/render/ui_shared.h"

#include <algorithm>
#include <vector>

namespace tau
{
    struct font_t;
    struct texture_t;
} // namespace tau

// 2D drawing over a view, in the output's pixels from its left top corner, +y down
namespace tau::ui
{
    struct text_layout_t;

    // sRGB, straight alpha; blended as such, like every design tool does
    struct color_t
    {
        u8 r = 255, g = 255, b = 255, a = 255;

        // 0xRRGGBB
        static constexpr color_t hex(u32 rgb, f32 alpha = 1.0f)
        {
            return {static_cast<u8>(rgb >> 16), static_cast<u8>(rgb >> 8), static_cast<u8>(rgb),
                    static_cast<u8>(std::clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f)};
        }
        // 0 .. 1
        static constexpr color_t from(vec4 v)
        {
            const auto unorm = [](f32 x) { return static_cast<u8>(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f); };
            return {unorm(v.x), unorm(v.y), unorm(v.z), unorm(v.w)};
        }
        constexpr operator vec4() const { return {r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f}; }
        constexpr u32 packed() const { return u32(r) | u32(g) << 8 | u32(b) << 16 | u32(a) << 24; }
        bool operator==(const color_t&) const = default;
    };

    struct rect_t
    {
        vec2 min;
        vec2 max;
    };

    // what quads are drawn under: moving, turning or fading them changes only this
    struct state_t
    {
        // of the output's pixels: axis_x * x + axis_y * y + offset
        vec2 axis_x = {1.0f, 0.0f};
        vec2 axis_y = {0.0f, 1.0f};
        vec2 offset;
        // output pixels, whatever the axes
        rect_t clip = {
            {-1e9f, -1e9f},
            {1e9f,  1e9f }
        };
        f32 opacity = 1.0f;
    };

    struct box_t
    {
        rect_t rect;
        color_t color;
        // from the left top corner clockwise
        vec4 radii;
        // inside the rect
        f32 border = 0.0f;
        color_t border_color;
        // softens the edge this far to either side: a shadow
        f32 blur = 0.0f;
        // x color; not drawn until loaded
        asset_t<texture_t> texture;
        rect_t uv = {
            {0.0f, 0.0f},
            {1.0f, 1.0f}
        };
    };

    // outline and blur reach as far as the font's distances (font_t::reach)
    struct text_look_t
    {
        color_t color;
        f32 outline = 0.0f;
        color_t outline_color = {0, 0, 0, 255};
        vec2 shadow_offset;
        f32 shadow_blur = 0.0f;
        color_t shadow_color = {0, 0, 0, 0};
    };

    // kept and drawn again as long as nothing in it changes; a reloaded font or texture needs it made anew
    struct TAU_ENGINE_API draw_list_t
    {
        // capacity kept; state 0 is the default one
        void clear();
        // for the quads after it
        u32 add_state(const state_t& state);
        void set_state(u32 index) { current = std::min(index, static_cast<u32>(states.size()) - 1); }

        void box(const box_t& box);
        void text(const font_t& font, const text_layout_t& layout, vec2 at, const text_look_t& look);

        std::vector<gpu::UiQuad> quads;
        // changed in place for animation
        std::vector<state_t> states = {state_t{}};
        u32 current = 0;
    };

    // copied for this frame; higher layers over lower ones, one layer's lists in call order. After post-processing, at
    // the output's size. Main thread
    TAU_ENGINE_API void draw(const draw_list_t& list, i32 layer = 0, u32 view_hash = renderer::frame::MAIN_VIEW);
} // namespace tau::ui
