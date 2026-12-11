#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_SKELETON_MAGIC = 0x4c4b5354; // "TSKL"
    constexpr u32 TAU_SKELETON_VERSION = 2;

    struct skeleton_header_t
    {
        u32 magic = TAU_SKELETON_MAGIC;
        u32 version = TAU_SKELETON_VERSION;
        u32 joint_count = 0;
    };

    struct joint_record_t
    {
        // -1 for a root
        i32 parent = -1;
        f32 translation[3] = {};
        f32 rotation[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        f32 scale[3] = {1.0f, 1.0f, 1.0f};
        // column major
        f32 inverse_bind[16] = {};

        u32 name_length = 0;
        u32 path_length = 0;
    };

    constexpr u32 TAU_CLIP_MAGIC = 0x504c4354; // "TCLP"
    constexpr u32 TAU_CLIP_VERSION = 2;

    struct clip_header_t
    {
        u32 magic = TAU_CLIP_MAGIC;
        u32 version = TAU_CLIP_VERSION;
        f32 duration = 0.0f;
        u32 channel_count = 0;
    };

    struct clip_channel_record_t
    {
        u8 path = 0;
        u8 interpolation = 0;
        u16 _pad = 0;
        u32 key_count = 0;
        u32 value_count = 0;
        // followed by the target: a node path from the prefab root, segments '/' separated, the n-th of equal
        // names among siblings suffixed "~n"
        u32 target_length = 0;
    };
} // namespace tau
