#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/render/frame.h"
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

    // the camera's effects with the volumes' overrides, the final pass with the view's blended profile
    // raw: scene colour as it is (debug views), saturated into the output
    void build(graph::graph_t& g, const frame::targets_t& t, const render_scene_t* scene, u32_t view_hash,
               const vec3& view_pos, const view_profile_t& profile, bool enabled, bool raw = false);
} // namespace tau::renderer::post
