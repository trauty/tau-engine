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

    // a custom title bar's areas, for the hit test of the events after it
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

    TAU_ENGINE_API void minimize();
    TAU_ENGINE_API void toggle_maximize();
    TAU_ENGINE_API bool maximized();
    TAU_ENGINE_API bool minimized();
    // the window manager's menu (move, size, close, ...) at a window point
    TAU_ENGINE_API void show_system_menu(vec2 at);

    namespace detail
    {
        void init(SDL_Window* window, bool custom_title_bar);
        void process(const SDL_Event& event);
        void shutdown();
    } // namespace detail
} // namespace tau::window
