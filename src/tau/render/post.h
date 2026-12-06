#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/render/view_profile.h"

// post effect chain (camera stack, post volumes) and the final pass into the output
namespace tau::renderer { struct render_scene_t; }

namespace tau::renderer::post
{
    // pins the final pass
    void init();
    void shutdown();

    // what the view's volumes blend onto: the scene camera's profile; post off (the editor's toggle) or no camera: the
    // editor's, auto exposure and neutral grading
    const view_profile_t& base_profile(const render_scene_t* scene, bool enabled);

    // what the post chain renders for a view
    struct view_t
    {
        const render_scene_t* scene = nullptr;
        u32_t view_hash = 0;
        // where the volumes blend
        vec3 position;
        // the view's blended profile (profile_blend::resolve); required
        const view_profile_t* profile = nullptr;
        // the scene camera's effects and the volumes' overrides; off: the editor's profile alone (base_profile)
        bool effects = true;
        // a debug view's values: clamped and encoded only, no effects and no anti-aliasing
        bool raw = false;
        aa_mode_e aa = aa_mode_e::OFF;
        // T2x: this frame's jitter (render_view_t::jitter) and the view's history
        vec2 jitter;
        history::history_t history;
    };

    // HDR effects -> final pass -> SMAA -> display effects -> output pass, into t.final_output
    void build(graph::graph_t& g, const frame::targets_t& t, const view_t& view);
} // namespace tau::renderer::post
