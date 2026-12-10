#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/view_profile.h"

#include <vector>

namespace tau
{
    struct material_t;

    // looks down its -Z, +Y up; the projection is reverse-Z with no far plane
    struct TAU_ENGINE_API camera_t
    {
        // vertical, degrees
        f32 fov_deg = 45.0f;
        f32 near_plane = 0.1f;
        // the main view shows the camera with the highest priority (camera_system::active)
        i32 priority = 0;

        view_profile_t profile;
        // single pass post effect materials, in order
        std::vector<asset_t<material_t>> effects;

        // runtime (camera_system::update): the output's aspect and the camera's matrices, without the renderer's
        // sub-pixel jitter (what gameplay projects with)
        f32 aspect = 16.0f / 9.0f;
        mat4 view;
        mat4 projection;
        mat4 view_proj;
    };
} // namespace tau