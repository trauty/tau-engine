#pragma once

#include "tau-editor/editor_camera.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"

#include <optional>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the scene view: its window, the editor camera's view of the world, and its options (debug view, post-processing, the
// renderer stats, which gizmos show everywhere)
namespace tau::editor::scene_view
{
    // the kinds; the selected ones show without their switch
    enum class gizmo_e : u8
    {
        COLLIDERS,
        LIGHTS,
        DECALS,
        GI_VOLUMES,
        REFLECTION_PROBES,
        FOG_VOLUMES,
        FORCE_FIELDS,
        PROFILE_VOLUMES,
        VIEW_LINKS,
        CLIP_PLANES,
        SOUNDS,
        COUNT,
    };

    enum class gizmo_level_e : u8
    {
        // not the selection's outline either
        NONE,
        SELECTED,
        // the selected ones and every one of the kinds switched on
        KINDS,
        COUNT,
    };

    struct options_t
    {
        renderer::frame::debug_view_e debug_view = renderer::frame::DEFAULT_DEBUG_VIEW;
        bool post_processing = true;
        bool stats = false;
        // bits by gizmo_e
        u32 gizmos = 0;
        gizmo_level_e scene_gizmos = gizmo_level_e::KINDS;
        gizmo_level_e game_gizmos = gizmo_level_e::NONE;
        // Play brings the game tab to the front, Stop the tab before it
        bool follow_play = true;
    };

    // one of them is the main view: the one in front, side by side the last one clicked
    enum class tab_e : u8
    {
        // from the editor's camera, also in Play: picking, gizmos, handles
        SCENE,
        // from the scene's camera, with the game's UI; in Play it takes the input
        GAME,
        COUNT,
    };

    struct view_t
    {
        // the image's corner and size in ImGui's desktop coordinates
        vec2 pos;
        vec2 size;
        // the output target's: the last non-empty size, 0 before the first
        u32 width = 0;
        u32 height = 0;
        // this frame's; a tab docked over the view clears both
        bool hovered = false;
        bool focused = false;

        editor_camera_t camera;
        // the camera's at the output's aspect, from the scene tab's last submit
        mat4 view;
        mat4 projection;
        mat4 view_proj;
    };

    void init();

    view_t& get();
    const options_t& options();
    // the saved ones (settings.cpp)
    void set_options(const options_t& options);
    tab_e tab();
    void show(tab_e tab);
    // the tab's: each has its own
    gizmo_level_e gizmo_level();
    // the kind's switch, for gizmo_level_e::KINDS
    bool shows(gizmo_e gizmo);
    // the settings file's names for them
    const char* gizmo_id(gizmo_e gizmo);
    const char* gizmo_level_id(gizmo_level_e level);

    // pixels count from the image's top left corner
    ray_t ray_through(const view_t& view, vec2 pixel);
    std::optional<vec2> to_pixel(const view_t& view, vec3 world);
    vec2 mouse_pixel(const view_t& view);
    bool inside(const view_t& view, vec2 pixel);

    // Play: the game has the input (input::has_focus), only in its tab. Play gives it; Escape (once the game has seen
    // it, and opened no menu by it), a click outside the view and the window's focus loss take it back; a click in the
    // view gives it again
    bool game_focused();
    void set_game_focus(bool focused);

    // the windows
    void draw(world_t& world, editor_context_t& ctx);
    // after the handles, which take the left button while hovered: a click without a drag asks for a pick
    void update(const editor_context_t& ctx);
    // the output target, the options, and in the scene tab the editor camera's view
    void submit();
} // namespace tau::editor::scene_view
