#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

#include <span>

namespace tau::renderer { struct render_scene_t; }

// the GI's world side (gi_probes.slang, gi_cache.slang): probe cascades around the main view, whose rays feed the
// world radiance cache (its entries shaded per material class, Lambert, coarse shadows, the probes' irradiance) and
// update the probes' irradiance and visibility atlas. Renderer-owned, sized by the settings, started over on a load.
// Local irradiance volumes (irradiance_volume_t) add probe grids sized by their content, a slot each by entity guid,
// one traced per frame beside the cascades (one new, moved or started over first); inside a volume it wins.
// The world data holds radiance x the world exposure, a power of two near the main view's exposure: taken at a start,
// stepped (the data rescaled, exact) once the view's exposure is more than WORLD_EV_DEAD_ZONE EV away; readers
// convert by their exposure / the world exposure.
// A start, a load, a cut of the main view or a directional light / sky edit boosts it (gi_settings_t.boost_frames):
// probes and cache entries follow at once, easing back to their hysteresis; until a point's cascades hold data it reads
// the GI-off ambient (the fade-in). Local changes (the scene's gi_changes) become regions, at most TAU_GI_REGIONS boxes
// merged, boosted the same way for as long. The data survives Play / Stop and hot reload; off frees it
namespace tau::renderer::gi
{
    constexpr f32 WORLD_EV_DEAD_ZONE = 2.0f;

    void init();
    void shutdown();

    // after the shadows, before the lighting: this frame's probe rays, cache shading and probe update around center
    // (the main view's position) into t.gi; nothing with the GI off or without a scene. exposure: the main view's as
    // the CPU last knew it (exposure::values_t.latest); cut: the main view cut this frame (history_t.cut)
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center, f32 exposure,
               bool cut);
    // after compile: GlobalData.gi of every view
    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals);
    // a pass reading the irradiance (tau_irradiance.slang), the SH of its sky fallback included (also without GI this
    // frame)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t);
    // this frame's world exposure (the world data holds radiance x it), 0 without GI this frame; after build
    f32 world_exposure();

    // the irradiance (E / pi, pre-exposed: the HDR dump's units) at each point for 6 normals (+x -x +y -y +z -z),
    // the view vector the normal, after this frame's update: a float4 (irradiance, the finest cascade holding the
    // point + TAU_GI_QUERY_VOLUME_STEP x (the local volume reading it + 1)) each, at most TAU_GI_QUERY_MAX / 6
    // points; invalid without GI this frame
    TAU_ENGINE_API graph::buffer_h query(graph::graph_t& g, const frame::targets_t& t, std::span<const vec3> points);

    // the next build starts the world data over as at a load, its ray rotations from measure's seed and its schedule
    // from the start (measure::start)
    void restart();

    bool is_view(frame::debug_view_e view);
    // a view written as display colours (no exposure, no tone mapping)
    bool is_raw_view(frame::debug_view_e view);
    // the cache's debug views at the G-buffer into t.scene_color
    void view(graph::graph_t& g, const frame::targets_t& t, u32_t view_hash, frame::debug_view_e view);

    struct stats_t
    {
        bool active = false;
        // world data started over since start
        u32_t resets = 0;
        // the frame's probe sets traced
        u32_t traced_sets = 0;
        u32_t rays = 0;
        f32 spacing = 0.0f;
        // the world exposure is 2^world_ev; its steps since start
        i32 world_ev = 0;
        u32_t world_steps = 0;
        // boosts started since start, the frames the current one has left
        u32_t boosts = 0;
        u32_t boost = 0;
        // live regions this frame, changes taken into regions since start
        u32_t regions = 0;
        u32_t region_changes = 0;
        // local volumes this frame, the slot traced (~0u: none), volumes started over since start (new, moved,
        // regridded, reset, data lost)
        u32_t volumes = 0;
        u32_t volume_traced = ~0u;
        u32_t volume_starts = 0;
    };
    TAU_ENGINE_API stats_t stats();
} // namespace tau::renderer::gi
