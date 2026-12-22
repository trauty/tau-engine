#pragma once

#include "tau/render/frame.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the transparent domain (transparent.slang): the level-0 meshlets of the scene's transparent instances inside the
// view, all instances' together sorted far to near by their bounding spheres' centres (merged meshes and nested
// instances blend in order), each double-sided meshlet's back faces before its front faces, drawn over the fogged image
// (or a copy of the lit image: the lit image stays the next frame's screen reuse source, transparent surfaces never
// enter it; a copy of the fogged image too where the anti-aliasing reads the image under them), depth-tested against
// the opaque surfaces; nothing enters the depth, motion or the visibility buffer. With view regions (regions.h) each
// region draws its own list (through its pyramid, with its camera, clipped at its exit) against a depth of its own
// (its pixels', a deeper link's surface where the view goes on, the nearest elsewhere), the deepest level first, the
// view's own list last against the links' surfaces on region pixels
namespace tau::renderer::transparency
{
    void init();
    void shutdown();

    // after the fog apply (fogged: it ran, v.scene_color is its own target); v.scene_color becomes the composite,
    // v.opaque_color the image under it where the anti-aliasing reads it (aa::reads_opaque)
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v, render_scene_t* scene,
               bool fogged);

    // before the first pass that blends over the opaque image (this module, particles): v.scene_color becomes a target
    // of its own, once a view: the lit image stays the reuse source, the fogged one stays where the anti-aliasing reads
    // it; true: copied now
    bool own_target(graph::graph_t& g, frame::view_targets_t& v, bool fogged);

    struct stats_t
    {
        // the scene's transparent instances, those drawn this frame (a meshlet inside the view; per list: the view's
        // and each view region's), their meshlets drawn, the draws (runs of one instance and pipeline in the sorted
        // order), the view regions drawing some
        u32 listed = 0;
        u32 drawn = 0;
        u32 meshlets = 0;
        u32 draws = 0;
        u32 regions = 0;
        // the image under them copied (no fog this frame, or the anti-aliasing reads it: aa::reads_opaque)
        bool copied = false;
    };
    // the view's this frame, as recorded
    stats_t stats(u32 view_hash);
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::transparency
