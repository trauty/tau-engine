#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

// the GI's screen side (gi_gather.slang, gi_denoise.slang, gi_upscale.slang): one cosine ray per gather texel (a
// scale^2 pixel block of the main view, the picked pixel rotating per frame), its radiance from last frame's lit image,
// the world radiance cache, the hit's material x the probes or the far field (gi.h's world data), into a luma SH pair
// blended into last frame's denoised pair; denoised by a separable bilateral filter at gather resolution; upscaled to
// full resolution at the shading normal (with the specular ratio, a near-field obscurance) and blended into the
// full-res history over seconds, the pixels without a matching gather texel from the probes. Pre-exposed histories.
// The directional occlusion (gi_occlusion.h) runs within the chain. Runs for the main view while the world data is
// there
namespace tau::renderer::gi_screen
{
    void init();
    void shutdown();

    // after the G-buffer and its producers, before the lighting: t.gi_screen; nothing without the world data (t.gi)
    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view,
               frame::debug_view_e debug_view);
    // the main view's denoised gather freed now (the GI off; its pairs go with the frame that leaves them out); not
    // in a frame that builds it
    void release(graph::graph_t& g);
    // a lighting pass reading the screen GI (the raw gather under its view: t.gi_screen.lit_from_gather)
    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t);
    // at record time: what that pass reads, for tau_screen_ambient.slang (zeros without the screen GI: the volumes)
    gpu::ScreenAmbientRefs ambient_refs(const graph::graph_t& g, const frame::targets_t::gi_screen_t& s);

    // the views keep the lighting: it is the next frame's screen reuse
    bool is_view(frame::debug_view_e view);
    // a view written as display colours (no exposure, no tone mapping)
    bool is_raw_view(frame::debug_view_e view);
    // after the lighting: the view into a target of its own that the later passes read as t.scene_color; the lit HDR
    // stays in the history pair
    void view(graph::graph_t& g, frame::targets_t& t, u32_t view_hash, frame::debug_view_e view);

    // the full-res history's frame count cap at the last build (t.gi_screen.gi's alpha stays below it)
    TAU_ENGINE_API f32 history_n_max();
} // namespace tau::renderer::gi_screen
