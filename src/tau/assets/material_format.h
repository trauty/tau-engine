#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32_t TAU_MATERIAL_MAGIC = 0x54414d54; // "TMAT"
    constexpr u32_t TAU_MATERIAL_VERSION = 6;

    // references: guid + path at cook time
    struct material_header_t
    {
        u32_t magic = TAU_MATERIAL_MAGIC;
        u32_t version = TAU_MATERIAL_VERSION;
        u64_t shader_guid = 0;
        u32_t shader_path_length = 0;
        u32_t texture_count = 0;
        u32_t sampler_count = 0;
        u32_t property_count = 0;
        // material_domain_e
        u32_t domain = 0;
        f32 alpha_cutoff = 0.5f;
        // both faces drawn, no back-face culling
        u32_t double_sided = 0;
    };

    struct cooked_texture_bind_t
    {
        u32_t name_hash = 0;
        u32_t path_length = 0;
        u64_t guid = 0;
    };

    struct cooked_sampler_bind_t
    {
        u32_t name_hash;
        u32_t sampler_value;
    };

    // how a property's value was written (its JSON type): the loader converts a scalar to its member's type
    enum class cooked_value_e : u32_t
    {
        F32,
        I32,
        U32,
        BOOL,
        F32_ARRAY,
    };

    struct cooked_property_t
    {
        u32_t name_hash;
        u32_t data_size;
        cooked_value_e kind;
    };
} // namespace tau