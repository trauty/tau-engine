#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// reflection probes (refl_probe.slang captures, tau_refl_probes.slang reads): reflection_probe_t boxes, a cube each by
// entity key, captured at runtime from the capture point. A ray per texel of a face into a staging cube (the radiance
// cache where the texel is wider than a cell, else the hit shaded with a directional light ray: the capture doesn't
// follow the view); the 6th face's frame downsamples it, takes its L1 SH (the refit's irradiance) and prefilters it
// into the probe's RGB9E5 cube. One probe at a time, settings' faces per frame: new probes first, then by how much
// changed since the capture (the lighting by frame::lighting_change, a gi_change touching the box by the share of the
// capture it spans; a full change at most) plus the age in rotations over every probe, blended into the last capture
// by that change at least (a full change replaces). A load's fade-in (gi.boost_frames) raises the faces so every probe
// finishes inside it, its refreshes replacing, easing back. A cube holds radiance x the power of two its capture took
// (the GI's world exposure, else the view's). Ready probes go into the frame's records smallest box first and a grid on
// the light grid's cells; the lighting's specular ambient reads them. Independent of the GI; off frees them
namespace tau::renderer::reflection_probes
{
    void init();
    void shutdown();

    // after the GI's world passes, before the screen GI: this frame's captures (lit with the main view's cascades and
    // decals) and the grid around the main view into w.refl_probes. exposure: the main view's as the CPU last knew it
    // (exposure::values_t.latest)
    void build(graph::graph_t& g, frame::world_targets_t& w, const frame::view_targets_t& main,
               const render_scene_t* scene, f32 exposure);
    // the next build starts over as at a load (measure::start)
    void restart();
    // after execute (also when the view graph did not run): faces that did not capture are captured again, a probe
    // whose finish did not run is captured anew
    void commit(const graph::graph_t& g);
    // after compile: GlobalData.refl_probes of every view
    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals);
    // a pass reading them (tau_refl_probes.slang)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w);

    // after the lighting: the probe term at the view's G-buffer into a target of its own that the later passes read
    // as v.scene_color
    void view(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& v);

    struct stats_t
    {
        bool active = false;
        // live this frame, ready (captured once)
        u32_t probes = 0;
        u32_t ready = 0;
        // this frame's faces and finished captures, captures since start
        u32_t faces = 0;
        u32_t finished = 0;
        u32_t captures = 0;
        // since start: captures of a fully changed probe, the oldest capture a ready probe held (frames)
        u32_t changed = 0;
        u32_t oldest = 0;
        // loads and starts (everything started over) since start
        u32_t starts = 0;
        // frames since the last load or start; the one every probe was first ready in (~0u: not yet)
        u32_t frame = 0;
        u32_t all_ready = ~0u;
        // the load fade-in's frames left
        u32_t fade_in = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32_t view_hash, stats::sink_t& out);
} // namespace tau::renderer::reflection_probes
