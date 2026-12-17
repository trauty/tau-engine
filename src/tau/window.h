#pragma once

#include "defines.h"
#include "math.h"

#include <span>

struct SDL_Window;
union SDL_Event;

namespace tau::window
{
    struct extent_t
    {
        i32 width = 0;
        i32 height = 0;
    };

    // window coordinates: SDL's (pixels on X11 and Windows, points on Wayland), as ImGui's main viewport less its
    // position
    struct rect_t
    {
        vec2 min;
        vec2 max;
    };

    // one size of the window's icon: RGBA8, rows packed, straight alpha
    struct icon_image_t
    {
        i32 width = 0;
        i32 height = 0;
        std::span<const u8> rgba;
    };

    // a custom title bar's areas for the hit test
    struct title_bar_t
    {
        // drags the window, a double-click toggles maximise
        rect_t bar;
        // what takes input over the bar: its buttons and menus, windows drawn over it
        std::span<const rect_t> holes;
        // a band inside the edges resizes, none while maximised
        f32 resize_border = 4.0f;
    };

    TAU_ENGINE_API SDL_Window* handle();
    TAU_ENGINE_API extent_t pixel_size();
    // the resize comes back as a window event
    TAU_ENGINE_API void set_size(i32 width, i32 height);

    // no OS decorations: the app draws its title bar and publishes it each frame (set_title_bar)
    // engine_config_t::custom_title_bar is the start state
    TAU_ENGINE_API void set_custom_title_bar(bool custom);
    TAU_ENGINE_API bool custom_title_bar();
    TAU_ENGINE_API void set_title_bar(const title_bar_t& title_bar);

    // the window's icon, smallest first: the first at 100 % display scale, larger ones at integer multiples of it for
    // higher scales (Wayland; X11 and Windows take the first alone, a Windows exe's icon resource draws better there);
    // false where the platform takes none (Wayland without xdg-toplevel-icon)
    TAU_ENGINE_API bool set_icon(std::span<const icon_image_t> images);

    TAU_ENGINE_API void minimize();
    TAU_ENGINE_API void toggle_maximize();
    TAU_ENGINE_API bool maximized();
    TAU_ENGINE_API bool minimized();

    namespace detail
    {
        void init(SDL_Window* window, bool custom_title_bar);
        void process(const SDL_Event& event);
        void shutdown();
    } // namespace detail
} // namespace tau::window
