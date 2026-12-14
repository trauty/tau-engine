#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"

namespace tau { struct editor_context_t; }

// the scene view's options: debug view, post-processing, the renderer stats and which gizmos show everywhere
namespace tau::editor::scene_view
{
    // the selected ones show without their switch
    enum class gizmo_e : u8
    {
        COLLIDERS,
        LIGHTS,
        DECALS,
        GI_VOLUMES,
        REFLECTION_PROBES,
        FOG_VOLUMES,
        PROFILE_VOLUMES,
        COUNT,
    };

    struct options_t
    {
        renderer::frame::debug_view_e debug_view = renderer::frame::DEFAULT_DEBUG_VIEW;
        bool post_processing = true;
        bool stats = false;
        // bits by gizmo_e
        u32 gizmos = 0;
    };

    void init(editor_context_t& ctx);

    const options_t& options();
    bool shows(gizmo_e gizmo);

    // the view strip's right side, on the strip's line at y (window coordinates)
    void draw_menus(const editor_context_t& ctx, f32 y);
} // namespace tau::editor::scene_view
