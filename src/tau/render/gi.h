#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer { struct render_scene_t; }

// the GI's world side (gi_probes.slang, gi_cache.slang): probe cascades around the main view, whose rays feed the
// world radiance cache (its entries shaded per material class, Lambert, coarse shadows). Renderer-owned, sized by the
// settings, started over on a load; the world data holds radiance x the world exposure
namespace tau::renderer::gi
{
    void init();
    void shutdown();

    // after the shadows, before the lighting: this frame's probe rays and cache shading around center (the main
    // view's position) into t.gi; nothing with the GI off or without a scene
    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center);
    // after compile: GlobalData.gi of every view
    void fill_globals(const graph::graph_t& g, const frame::targets_t& t, gpu::GlobalData& globals);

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
    };
    TAU_ENGINE_API stats_t stats();
} // namespace tau::renderer::gi
