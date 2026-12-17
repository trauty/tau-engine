#include "window.h"

#include "tau/defines.h"
#include "tau/log.h"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_surface.h>
#include <SDL3/SDL_video.h>
#include <vector>

#if TAU_PLATFORM_WIN
    #include <string>
    #include <windows.h>
    // needs windows.h first
    #include <dwmapi.h>
#endif

namespace tau::window
{
    namespace
    {
        SDL_Window* g_window = nullptr;
        bool g_custom = false;

        // the hit test runs inside the event pump (Windows' modal move loop too): main thread only
        rect_t g_bar{};
        std::vector<rect_t> g_holes;
        f32 g_border = 0.0f;

        bool inside(const rect_t& rect, vec2 p)
        { return p.x >= rect.min.x && p.y >= rect.min.y && p.x < rect.max.x && p.y < rect.max.y; }

        bool on_bar(vec2 p)
        {
            if (!inside(g_bar, p)) { return false; }
            for (const rect_t& hole : g_holes)
            {
                if (inside(hole, p)) { return false; }
            }
            return true;
        }

        SDL_HitTestResult resize_edge(SDL_Window* window, vec2 p)
        {
            if (g_border <= 0.0f || (SDL_GetWindowFlags(window) & SDL_WINDOW_MAXIMIZED)) { return SDL_HITTEST_NORMAL; }

            int w = 0, h = 0;
            SDL_GetWindowSize(window, &w, &h);
            const f32 right_x = static_cast<f32>(w);
            const f32 bottom_y = static_cast<f32>(h);

            const bool left = p.x < g_border;
            const bool right = p.x >= right_x - g_border;
            const bool top = p.y < g_border;
            const bool bottom = p.y >= bottom_y - g_border;
            if (!left && !right && !top && !bottom) { return SDL_HITTEST_NORMAL; }

            // corners take a longer stretch of each edge
            const f32 corner = g_border * 4.0f;
            const bool near_left = p.x < corner;
            const bool near_right = p.x >= right_x - corner;
            const bool near_top = p.y < corner;
            const bool near_bottom = p.y >= bottom_y - corner;

            if ((top && near_left) || (left && near_top)) { return SDL_HITTEST_RESIZE_TOPLEFT; }
            if ((top && near_right) || (right && near_top)) { return SDL_HITTEST_RESIZE_TOPRIGHT; }
            if ((bottom && near_left) || (left && near_bottom)) { return SDL_HITTEST_RESIZE_BOTTOMLEFT; }
            if ((bottom && near_right) || (right && near_bottom)) { return SDL_HITTEST_RESIZE_BOTTOMRIGHT; }
            if (top) { return SDL_HITTEST_RESIZE_TOP; }
            if (bottom) { return SDL_HITTEST_RESIZE_BOTTOM; }
            return left ? SDL_HITTEST_RESIZE_LEFT : SDL_HITTEST_RESIZE_RIGHT;
        }

        SDL_HitTestResult SDLCALL hit_test(SDL_Window* window, const SDL_Point* area, void*)
        {
            const vec2 p = {static_cast<f32>(area->x), static_cast<f32>(area->y)};
            SDL_HitTestResult result = SDL_HITTEST_NORMAL;
            if (!(SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN))
            {
                result = resize_edge(window, p);
                if (result == SDL_HITTEST_NORMAL && on_bar(p)) { result = SDL_HITTEST_DRAGGABLE; }
            }

            return result;
        }

#if TAU_PLATFORM_WIN
        HWND hwnd_of(SDL_Window* window)
        {
            return static_cast<HWND>(
                SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
        }

        // the drop shadow through a 1 px frame inside the client area, Windows 11's rounded corners
        void set_dwm_frame(bool custom)
        {
            HWND hwnd = hwnd_of(g_window);
            if (!hwnd) { return; }

            const MARGINS margins = custom ? MARGINS{1, 1, 1, 1} : MARGINS{0, 0, 0, 0};
            DwmExtendFrameIntoClientArea(hwnd, &margins);
            // fails before Windows 11
            const DWM_WINDOW_CORNER_PREFERENCE corner = custom ? DWMWCP_ROUND : DWMWCP_DEFAULT;
            DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, &corner, sizeof(corner));
        }
#endif

        // the window manager's menu (move, size, close, ...) at a window point
        void show_system_menu(vec2 at)
        { SDL_ShowWindowSystemMenu(g_window, static_cast<int>(at.x), static_cast<int>(at.y)); }

        void apply(bool custom)
        {
            if (!SDL_SetWindowHitTest(g_window, custom ? hit_test : nullptr, nullptr))
            {
                TAU_LOG_WARN("WINDOW", "No hit test for the title bar: {}", SDL_GetError());
            }
#if TAU_PLATFORM_WIN
            set_dwm_frame(custom);
#endif
        }
    } // namespace

    SDL_Window* handle() { return g_window; }

    extent_t pixel_size()
    {
        extent_t size;
        if (g_window) { SDL_GetWindowSizeInPixels(g_window, &size.width, &size.height); }
        return size;
    }

    void set_size(i32 width, i32 height)
    {
        if (g_window) { SDL_SetWindowSize(g_window, width, height); }
    }

    void set_custom_title_bar(bool custom)
    {
        if (!g_window || custom == g_custom) { return; }
        g_custom = custom;

#if TAU_PLATFORM_WIN
        // ImGui's SDL backend sets it to 0 for its panel windows: the main window would lose the caption style, and
        // with it snapping and the animations
        const char* hint = SDL_GetHint("SDL_BORDERLESS_WINDOWED_STYLE");
        const bool had_hint = hint != nullptr;
        const std::string previous = had_hint ? hint : "";
        SDL_SetHint("SDL_BORDERLESS_WINDOWED_STYLE", "1");
#endif
        SDL_SetWindowBordered(g_window, !custom);
#if TAU_PLATFORM_WIN
        if (had_hint) { SDL_SetHint("SDL_BORDERLESS_WINDOWED_STYLE", previous.c_str()); }
        else
        {
            SDL_ResetHint("SDL_BORDERLESS_WINDOWED_STYLE");
        }
#endif
        apply(custom);
    }

    bool custom_title_bar() { return g_custom; }

    void set_title_bar(const title_bar_t& title_bar)
    {
        g_bar = title_bar.bar;
        g_holes.assign(title_bar.holes.begin(), title_bar.holes.end());
        g_border = title_bar.resize_border;
    }

    bool set_icon(std::span<const icon_image_t> images)
    {
        if (!g_window || images.empty()) { return false; }

        std::vector<SDL_Surface*> surfaces;
        for (const icon_image_t& image : images)
        {
            const size_t bytes = static_cast<size_t>(image.width) * static_cast<size_t>(image.height) * 4;
            if (image.width <= 0 || image.height <= 0 || image.rgba.size() < bytes)
            {
                TAU_LOG_WARN("WINDOW", "Icon image {}x{} without its pixels", image.width, image.height);
                continue;
            }
            // SDL copies an icon, the pixels are only read
            SDL_Surface* surface = SDL_CreateSurfaceFrom(image.width, image.height, SDL_PIXELFORMAT_RGBA32,
                                                         const_cast<u8*>(image.rgba.data()), image.width * 4);
            if (surface) { surfaces.push_back(surface); }
        }

        bool set = !surfaces.empty();
        for (size_t i = 1; set && i < surfaces.size(); i++)
        {
            set = SDL_AddSurfaceAlternateImage(surfaces[0], surfaces[i]);
        }
        set = set && SDL_SetWindowIcon(g_window, surfaces[0]);
        if (!set) { TAU_LOG_INFO("WINDOW", "No window icon: {}", SDL_GetError()); }

        for (SDL_Surface* surface : surfaces) { SDL_DestroySurface(surface); }
        return set;
    }

    void minimize()
    {
        if (g_window) { SDL_MinimizeWindow(g_window); }
    }

    void toggle_maximize()
    {
        if (!g_window) { return; }
#if TAU_PLATFORM_WIN
        // as the caption's own buttons and a double-click: SDL_MaximizeWindow skips SDL's fit of a borderless window,
        // which then hangs past the screen by the frame width
        if (HWND hwnd = hwnd_of(g_window))
        {
            SendMessageW(hwnd, WM_SYSCOMMAND, maximized() ? SC_RESTORE : SC_MAXIMIZE, 0);
            return;
        }
#endif
        if (maximized()) { SDL_RestoreWindow(g_window); }
        else
        {
            SDL_MaximizeWindow(g_window);
        }
    }

    bool maximized() { return g_window && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_MAXIMIZED); }

    bool minimized() { return g_window && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_MINIMIZED); }

    namespace detail
    {
        void init(SDL_Window* window, bool custom_title_bar)
        {
            g_window = window;
            g_custom = window && custom_title_bar;
            if (g_custom) { apply(true); }
        }

        void process(const SDL_Event& event)
        {
            if (!g_custom || SDL_GetWindowFromEvent(&event) != g_window) { return; }

            // the window menu, as on an OS title bar
            if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_RIGHT)
            {
                const vec2 p = {event.button.x, event.button.y};
                if (on_bar(p) && !(SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN)) { show_system_menu(p); }
                return;
            }

            // X11 / Wayland give a press on the bar to the window manager: SDL counts them (lib/SDL3/patches), a
            // double-click's second starts no move; Windows' caption maximises by itself (data1 0)
            if (event.type == SDL_EVENT_WINDOW_HIT_TEST && event.window.data1 == 2) { toggle_maximize(); }
        }

        void shutdown()
        {
            g_window = nullptr;
            g_custom = false;
            g_bar = {};
            g_holes = {};
            g_border = 0.0f;
            SDL_QuitSubSystem(SDL_INIT_VIDEO);
            SDL_Quit();
        }
    } // namespace detail
} // namespace tau::window
