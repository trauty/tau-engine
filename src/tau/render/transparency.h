#pragma once

#include "tau/render/frame.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the transparent domain (transparent.slang): the level-0 meshlets of the scene's transparent instances inside the
// view, all instances' together sorted far to near by their bounding spheres' centres (merged meshes and nested
// instances blend in order), each double-sided meshlet's back faces before its front faces, drawn over the fogged image
// (or a copy of the lit image: the lit image stays the next frame's screen reuse source, transparent surfaces never
// enter it), depth-tested against the opaque surfaces; nothing enters the depth, motion or the visibility buffer
namespace tau::renderer::transparency
{
    void init();
    void shutdown();

    // after the fog apply (fogged: it ran, v.scene_color is its own target); v.scene_color becomes the composite
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v, render_scene_t* scene,
               bool fogged);

    struct stats_t
    {
        // the scene's transparent instances, those drawn this frame (a meshlet inside the view), their meshlets drawn,
        // the draws (runs of one instance and pipeline in the sorted order)
        u32_t listed = 0;
        u32_t drawn = 0;
        u32_t meshlets = 0;
        u32_t draws = 0;
        // the lit image copied for them (no fog this frame)
        bool copied = false;
    };
    // the view's this frame, as recorded
    stats_t stats(u32_t view_hash);
    // stats provider
    void write_stats(u32_t view_hash, stats::sink_t& out);
} // namespace tau::renderer::transparency
