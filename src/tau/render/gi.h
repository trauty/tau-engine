#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the GI's world side (gi_probes.slang, gi_cache.slang): probe cascades around the main view, whose rays feed the
// world radiance cache (its entries shaded per material class, Lambert, coarse shadows, the probes' irradiance; which
// entries and hits are shaded doesn't depend on the order rays finish, so GI runs repeat bit for bit) and update the
// probes' irradiance and visibility atlas. With gi.bounce_rays the main view's gather hands on rays whose entry was
// missing or old (gi_gather.slang cs_gi_gather_wanted), traced again with the next frame's probe rays: surfaces only the
// screen's rays reach. Renderer-owned, sized by the settings, started over on a load.
// Local irradiance volumes (irradiance_volume_t) add probe grids sized by their content, a slot each by entity guid,
// one traced per frame beside the cascades (one new, moved or started over first); inside a volume it wins. The far
// side of a view link (regions.h) the cascades hold only coarser than its camera would gets a volume of its own in
// front of its exit, at the level that camera reads it at, the camera an anchor of the radiance cache.
// The world data holds radiance x the world exposure, a power of two near the main view's exposure: taken at a start,
// stepped (the data rescaled, exact) once the view's exposure is more than WORLD_EV_DEAD_ZONE EV away; readers
// convert by their exposure / the world exposure.
// A start, a load, a cut of the main view or a full lighting change (frame::lighting_change) boosts it
// (gi_settings_t.boost_frames): probes and cache entries follow at once, easing back to their hysteresis; a smaller
// change starts lower on the same ramp (a slow drift stays near the hysteresis); until a point's cascades hold data it
// reads the GI-off ambient (the fade-in). Local changes (the scene's gi_changes) become regions, at most TAU_GI_REGIONS
// boxes merged, boosted the same way for as long; the reach of a light or a glowing surface longer (LIGHT_LIFE). The
// data survives Play / Stop and hot reload; off frees it
namespace tau::renderer::gi
{
    constexpr f32 WORLD_EV_DEAD_ZONE = 2.0f;

    void init();
    void shutdown();

    // after the shadows, before the lighting: this frame's probe rays, cache shading and probe update around the main
    // view into w.gi (its hits read the main view's cascades and decals); nothing with the GI off or without a scene.
    // exposure: the main view's as the CPU last knew it (exposure::values_t.latest)
    void build(graph::graph_t& g, frame::world_targets_t& w, const frame::view_targets_t& main,
               const render_scene_t* scene, f32 exposure);
    // after execute (also when the view graph did not run): world passes that did not run start the GI over
    void commit(const graph::graph_t& g);
    // after compile: GlobalData.gi of every view (the main view's decals)
    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& main,
                      gpu::GlobalData& globals);
    // a pass reading the irradiance (tau_irradiance.slang), the SH of its sky fallback included (also without GI this
    // frame)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w);
    // how far (m) a glowing surface of that power (render_scene_t::gi_change_t) lights others visibly
    f32 emitter_reach(f32 power, f32 exposure);
    // this frame's world exposure (the world data holds radiance x it), 0 without GI this frame; after build
    f32 world_exposure();
    // the finest cascade whose window holds pos a probe in from its faces, TAU_GI_CASCADES outside them or without GI
    // this frame; after build
    u32 cascade_at(const vec3& pos);

    // the next build starts the world data over as at a load, its ray rotations from measure's seed and its schedule
    // from the start (measure::start)
    void restart();

    // the cache's debug views at the view's G-buffer into v.scene_color
    void view(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v);

    struct stats_t
    {
        bool active = false;
        // world data started over since start
        u32 resets = 0;
        // the frame's probe sets traced
        u32 traced_sets = 0;
        u32 rays = 0;
        f32 spacing = 0.0f;
        // the world exposure is 2^world_ev; its steps since start
        i32 world_ev = 0;
        u32 world_steps = 0;
        // boosts started since start, the frames the current one has left, frames a partial lighting change eased
        u32 boosts = 0;
        u32 boost = 0;
        u32 eased = 0;
        // live regions this frame, changes taken into regions since start
        u32 regions = 0;
        u32 region_changes = 0;
        // local volumes this frame (the far sides' too), the slot traced (~0u: none), volumes started over since
        // start (new, moved a spacing or more in a frame, regridded, reset, data lost)
        u32 volumes = 0;
        // the far sides' volumes this frame
        u32 far_sides = 0;
        u32 volume_traced = ~0u;
        u32 volume_starts = 0;
        // the radiance cache, while stats are on (read back a few frames late): the newest frame's entries requested,
        // shaded, requests a full window dropped; frames counted since start, those over the budget, the most
        // requests in one, drops in all
        u32 cache_requests = 0;
        u32 cache_jobs = 0;
        u32 cache_budget = 0;
        u32 cache_dropped = 0;
        // estimated from the part of the table swept
        u32 cache_live = 0;
        u32 cache_frames = 0;
        u32 cache_over = 0;
        u32 cache_peak = 0;
        u32 cache_dropped_total = 0;
        // the main view's gather rays traced again for their cell
        u32 cache_wanted = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::gi
