#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/rhi/graph.h"

// SMAA on the display image, between the final pass and the display effects (smaa.slang, smaa_t2x.slang; the vendored
// shader in assets/shaders/smaa, its tables in include/smaa). 1x: luma edges on the encoded image, blended along
// them. T2x: the projection alternates two sub-pixel offsets (frame.cpp), each frame is blended as 1x and resolved
// with last frame's, reprojected by the motion and weighted down where the motion changed
namespace tau::renderer::smaa
{
    // the area and search tables, the kernels
    void init();
    void shutdown();

    // T2x's offset of the geometry in pixels this frame (render_view_t::jitter), alternating
    vec2 t2x_jitter(u64_t frame);

    struct input_t
    {
        aa_mode_e mode = aa_mode_e::OFF;
        u32_t view_hash = 0;
        // RGB10A2, sRGB-encoded
        graph::image_h display;
        // T2x: the G-buffer's uv offset to last frame
        graph::image_h motion;
        // T2x: this frame's offset (picks the subsample indices)
        vec2 jitter;
        // T2x: the view's history (its pair's parity; valid: last frame's images may be read)
        history::history_t history;
    };

    // the anti-aliased display image; the display image itself when off (T2x's pair is freed then)
    graph::image_h build(graph::graph_t& g, const input_t& in);

    // a measurement switch: the edges and the blend read this sampled image (RGBA8, the display image's size, encoded)
    // instead of the display image (the runner's --smaa-input); BINDLESS_NULL_HANDLE: off
    TAU_ENGINE_API void set_input_override(u32_t sampled_id);
} // namespace tau::renderer::smaa
