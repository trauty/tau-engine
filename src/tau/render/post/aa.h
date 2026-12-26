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
    // the geometry's offset this frame in render pixels, +y down (a sample sits at pixel + 0.5 - jitter), at index (the
    // noise frame + the seed's offset: both restart with measure::start, repeatable runs): T2x alternates two positions
    // by the index's parity, TAA walks the R2 sequence, FSR3 its Halton sequence (as long as the scale asks); zero in
    // the other modes
    vec2 jitter(aa_mode_e mode, u32 index, f32 render_scale);

    // the modes that resolve into the output from a smaller render resolution (FSR3); the rest render at the output's
    constexpr bool upscales(aa_mode_e mode) { return mode == aa_mode_e::FSR3; }

    // the render resolution for an output: the output's scaled by render_scale where the mode upscales (at least 1x1)
    VkExtent2D render_extent(aa_mode_e mode, f32 render_scale, VkExtent2D output);

    // the pixel grid the textures filter for (GlobalData.lod_size): the render resolution, the output's where the mode
    // upscales; TAA and FSR3 twice that (AMD's mip bias log2(render / output) - 1: their accumulation resolves the
    // detail)
    VkExtent2D lod_extent(aa_mode_e mode, VkExtent2D render, VkExtent2D output);

    // a view as its anti-aliasing reads it
    struct view_t
    {
        aa_mode_e mode = aa_mode_e::OFF;
        // this frame's (render_view_t::jitter)
        vec2 jitter;
        // what the resolve writes: the view's output size (the render size = the input's, smaller where it upscales)
        VkExtent2D output{};
        // the resolve's sharpening where it has one (FSR3's RCAS), 0 none (aa_settings_t::sharpness)
        f32 sharpness = 0.0f;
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
        // the HDR before transparent surfaces drew over it (frame::view_targets_t::opaque_color), invalid where none
        // drew: their motion is not the G-buffer's (FSR3's reactive mask)
        graph::image_h opaque;
        // the HDR where particles drew over it, its alpha the share they left uncovered; invalid where none drew. They
        // move on their own: the history under them is another place's
        graph::image_h coverage;
    };

    // the modes that read the HDR before transparent surfaces drew (aa::view_t::opaque): transparency keeps it then
    constexpr bool reads_opaque(aa_mode_e mode) { return mode == aa_mode_e::FSR3; }

    // the modes with a history (aa::view_t::coverage)
    constexpr bool reads_coverage(aa_mode_e mode)
    { return mode == aa_mode_e::SMAA_T2X || mode == aa_mode_e::TAA || mode == aa_mode_e::FSR3; }
} // namespace tau::renderer::aa
