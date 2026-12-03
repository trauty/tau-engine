#pragma once

#include "tau/render/frame.h"

namespace tau::renderer { struct render_scene_t; }

// the transparent domain (transparent.slang): the scene's transparent instances inside the main view, sorted far to
// near by their boxes' centres, drawn at level 0 over the fogged image (or a copy of the lit image: the lit image stays
// the next frame's screen reuse source, transparent surfaces never enter it), a double-sided instance's back faces
// before its front faces, depth-tested against the opaque surfaces; nothing enters the depth, motion or the visibility
// buffer
namespace tau::renderer::transparency
{
    void init();
    void shutdown();

    // after the fog apply (fogged: it ran, t.scene_color is its own target); t.scene_color becomes the composite
    void build(graph::graph_t& g, frame::targets_t& t, render_scene_t* scene, const frame::render_view_t& view,
               bool fogged);

    struct stats_t
    {
        // the scene's transparent instances, those drawn this frame (inside the view), their draws (two-sided: two)
        u32_t listed = 0;
        u32_t drawn = 0;
        u32_t draws = 0;
        // the lit image copied for them (no fog this frame)
        bool copied = false;
    };
    // this frame's, as recorded
    TAU_ENGINE_API stats_t stats();
} // namespace tau::renderer::transparency
