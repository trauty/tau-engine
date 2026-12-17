#pragma once

#include "imgui.h"
#include "tau/defines.h"

// the editor's look: colour tokens and size steps from src/tau-editor/resources/theme.json (plan: EDITOR_DESIGN.md),
// mapped onto ImGui's style and read by tau's own widgets; the Theme window edits and saves the file
namespace tau::editor::theme
{
    enum class color_e : u8
    {
        CANVAS,
        SURFACE,
        SURFACE_ELEVATED,
        BORDER,
        BORDER_ELEVATED,
        TEXT_DISABLED,
        TEXT_MUTED,
        TEXT_SECONDARY,
        TEXT,
        HOVER,
        ACCENT,
        ACCENT_HOVER,
        ACCENT_PRESSED,
        ON_ACCENT,
        ACCENT_SUBTLE,
        ERROR_TEXT,
        ERROR_BASE,
        ERROR_SUBTLE,
        ON_ERROR,
        WARNING_TEXT,
        WARNING_BASE,
        WARNING_SUBTLE,
        ON_WARNING,
        INFO_TEXT,
        INFO_BASE,
        INFO_SUBTLE,
        ON_INFO,
        COUNT,
    };

    // spacing steps, 2 / 4 / 6 / 8 / 12 / 16 / 24 px at UI scale 1 as shipped
    enum class space_e : u8
    {
        XXS,
        XS,
        S,
        M,
        L,
        XL,
        XXL,
        COUNT,
    };

    enum class radius_e : u8
    {
        // frames, buttons, grabs, tabs
        SMALL,
        // popups, tiles, chips
        MEDIUM,
        COUNT,
    };

    // the file and the fonts, after ImGui's context; ImGui's dark style without the file
    void init();
    void set_ui_scale(f32 scale);
    // before the frame: an edit from the window or a changed file is applied
    void update();
    // the Theme window (Debug menu)
    void draw_window();

    ImU32 color(color_e token, f32 alpha = 1.0f);
    ImVec4 color_vec(color_e token, f32 alpha = 1.0f);
    // top over base, opaque: hovered and pressed shades (HOVER over a surface, twice as strong when pressed)
    ImVec4 over(color_e base, color_e top, f32 strength = 1.0f);
    // at the UI scale
    f32 space(space_e step);
    f32 radius(radius_e step);

    // Inter SemiBold: headers, section titles; the body font where it is missing
    ImFont* heading_font();
} // namespace tau::editor::theme
