#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_MATERIAL_MAGIC = 0x54414d54; // "TMAT"
    constexpr u32 TAU_MATERIAL_VERSION = 6;

    // references: guid + path at cook time
    struct material_header_t
    {
        u32 magic = TAU_MATERIAL_MAGIC;
        u32 version = TAU_MATERIAL_VERSION;
        u64 shader_guid = 0;
        u32 shader_path_length = 0;
        u32 texture_count = 0;
        u32 sampler_count = 0;
        u32 property_count = 0;
        // material_domain_e
        u32 domain = 0;
        f32 alpha_cutoff = 0.5f;
        // both faces drawn, no back-face culling
        u32 double_sided = 0;
    };

    struct cooked_texture_bind_t
    {
        u32 name_hash = 0;
        u32 path_length = 0;
        u64 guid = 0;
    };

    struct cooked_sampler_bind_t
    {
        u32 name_hash;
        u32 sampler_value;
    };

    // how a property's value was written (its JSON type): the loader converts a scalar to its member's type
    enum class cooked_value_e : u32
    {
        F32,
        I32,
        U32,
        BOOL,
        F32_ARRAY,
    };

    struct cooked_property_t
    {
        u32 name_hash;
        u32 data_size;
        cooked_value_e kind;
    };
} // namespace tau