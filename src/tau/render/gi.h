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
// The world data holds radiance x the world exposure, a power of two near the main view's exposure: taken at a start,
// stepped (the data rescaled, exact) once the view's exposure is more than WORLD_EV_DEAD_ZONE EV away; readers
// convert by their exposure / the world exposure
namespace tau::renderer::gi
{
    constexpr f32 WORLD_EV_DEAD_ZONE = 2.0f;

    void init();
    void shutdown();

    // after the shadows, before the lighting: this frame's probe rays, cache shading and probe update around center
    // (the main view's position) into t.gi; nothing with the GI off or without a scene. exposure: the main view's as
    // the CPU last knew it (exposure::values_t.latest)
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center, f32 exposure);
    // after compile: GlobalData.gi of every view
    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals);
    // a pass reading the irradiance (tau_irradiance.slang; its sky fallback: sky::use); nothing without GI this frame
    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t);

    // the irradiance (E / pi, pre-exposed: the HDR dump's units) at each point for 6 normals (+x -x +y -y +z -z),
    // the view vector the normal, after this frame's update: a float4 (irradiance, the finest cascade holding the
    // point) each, at most TAU_GI_QUERY_MAX / 6 points; invalid without GI this frame
    TAU_ENGINE_API graph::buffer_h query(graph::graph_t& g, const frame::targets_t& t, std::span<const vec3> points);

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
    };
    TAU_ENGINE_API stats_t stats();
} // namespace tau::renderer::gi
