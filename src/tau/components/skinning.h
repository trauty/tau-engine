#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

#include <vector>

namespace tau
{
    struct skeleton_t;
    struct clip_t;

    struct TAU_ENGINE_API joint_pose_t
    {
        vec3 translation;
        quat rotation;
        vec3 scale = {1.0f, 1.0f, 1.0f};
    };

    struct TAU_ENGINE_API skinned_mesh_t
    {
        // none: morph targets only
        asset_t<skeleton_t> skeleton;
        // what the skeleton's root joints are relative to
        ecs::entity_t skeleton_root = ecs::NULL_ENTITY;
        // per morph target; shorter than the mesh's targets: the mesh's defaults for the rest
        std::vector<f32> morph_weights;

        std::vector<joint_pose_t> pose;
        std::vector<mat4> palette;
        vec3 bounds_min;
        vec3 bounds_max;
        // bumped when the palette or the morph weights change; the renderer deforms on a new value
        u64_t pose_version = 0;
        // the pose or the weights were written: the palette is built again after the transform update
        bool pose_dirty = true;
    };

    struct TAU_ENGINE_API socket_t
    {
        // the entity with the skinned_mesh_t
        ecs::entity_t owner = ecs::NULL_ENTITY;
        u32_t joint = 0;
        // relative to the joint
        vec3 offset_position;
        quat offset_rotation;
        vec3 offset_scale = {1.0f, 1.0f, 1.0f};
    };

    enum class clip_binding_e : u8_t
    {
        NONE,
        JOINT,
        TRANSFORM,
        WEIGHTS,
    };

    // a channels target
    struct TAU_ENGINE_API clip_binding_t
    {
        u32_t channel = 0;
        clip_binding_e kind = clip_binding_e::NONE;
        ecs::entity_t entity = ecs::NULL_ENTITY;
        u32_t joint = 0;
    };

    // plays a clip on the entities below it (joints, transforms, morph weights) in Play and the runner (no preview yet)
    struct TAU_ENGINE_API clip_player_t
    {
        asset_t<clip_t> clip;
        // seconds
        f32 time = 0.0f;
        f32 speed = 1.0f;
        bool loop = true;
        bool playing = true;

        // runtime: channel targets resolved, again when the clip or the hierarchy below changes or a target loses its
        // component (not on a rename)
        std::vector<clip_binding_t> bindings;
        u64_t bound_clip = 0;
        u32_t bound_hierarchy = 0;
        bool bound = false;
        // the time last written to the targets, a paused player writes only when it changes
        f32 applied_time = -1.0f;
    };
} // namespace tau
