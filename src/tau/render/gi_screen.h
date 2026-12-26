#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

// the GI's screen side (gi_gather.slang, gi_denoise.slang, gi_upscale.slang): one cosine ray per gather texel (a
// scale^2 pixel block of the view, the picked pixel rotating per frame), its radiance from last frame's lit image, the
// world radiance cache, the hit's material x the probes or the sky (gi.h's world data), as E / pi and its slope over
// the normals blended into last frame's denoised gather; denoised by a separable bilateral filter at gather resolution;
// upscaled to full resolution at the shading normal (with the specular ratio, a near-field obscurance) and blended into
// the full-res history over seconds, the pixels without a matching gather texel from the probes. Pre-exposed histories.
// The directional occlusion (gi_occlusion.h) runs within the chain. Runs in every view while the world data is there
// (the world data stays around the main view)
namespace tau::renderer::gi_screen
{
    void init();
    void shutdown();

    // after the G-buffer and its producers, before the lighting: v.gi_screen; nothing without the world data (w.gi)
    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v);
    // every view's denoised gather freed now (the GI off; its pairs go with the frame that leaves them out); not in a
    // frame that builds it
    void release(graph::graph_t& g);
    // a lighting pass reading the screen GI (the raw gather under its view: v.gi_screen.lit_from_gather)
    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& v);
    // at record time: what that pass reads, for tau_screen_ambient.slang (zeros without the screen GI: the volumes)
    gpu::ScreenAmbientRefs ambient_refs(const graph::graph_t& g, const frame::view_targets_t::gi_screen_t& s);

    // after the lighting: the debug view into a target of its own that the later passes read as v.scene_color; the
    // lit HDR stays in the history pair
    void view(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v);

    // the full-res history's frame count cap at the view's last build (v.gi_screen.gi's alpha stays below it; measure)
    f32 history_n_max(u32 view_hash = frame::MAIN_VIEW);
} // namespace tau::renderer::gi_screen
