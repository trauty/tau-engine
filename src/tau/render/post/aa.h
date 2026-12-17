#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/rhi/graph.h"

// the anti-aliasing slot's shared parts: the sub-pixel jitter per mode and what a mode reads of its view beside the
// image (TAA on the HDR: taa.h, SMAA on the display image: smaa.h)
namespace tau::renderer::aa
{
    // the geometry's offset this frame in pixels, +y down (a sample sits at pixel + 0.5 - jitter), at index (the noise
    // frame + the seed's offset: both restart with measure::start, repeatable runs): T2x alternates two positions by
    // the index's parity, TAA walks the R2 sequence, FSR3 its Halton sequence; zero in the other modes
    vec2 jitter(aa_mode_e mode, u32 index);

    // a view as its anti-aliasing reads it
    struct view_t
    {
        aa_mode_e mode = aa_mode_e::OFF;
        // this frame's (render_view_t::jitter)
        vec2 jitter;
        // the lens, for resolves that reason in view depth (FSR): the near plane (reverse Z, no far plane), tan of the
        // half field of view (x, y)
        f32 z_near = 0.0f;
        vec2 tan_half_fov;
        // the view's hash, parity and validity
        history::history_t history;
        // the G-buffer's uv offset to last frame (jitter-free); the depth (reverse Z) and last frame's
        graph::image_h motion;
        graph::image_h depth;
        graph::image_h prev_depth;
    };
} // namespace tau::renderer::aa
