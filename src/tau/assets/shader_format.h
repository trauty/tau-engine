#pragma once

#include "tau/defines.h"
namespace tau
{
    constexpr u32_t TAU_SHADER_MAGIC = 0x44485354; // "TSHD"
    constexpr u32_t TAU_SHADER_VERSION = 8;

    inline constexpr const char* SHADER_ENTRY_COMPUTE = "computeMain";
    inline constexpr const char* SHADER_ENTRY_VERTEX = "vertexMain";
    inline constexpr const char* SHADER_ENTRY_FRAGMENT = "fragmentMain";

    // what a cooked shader is, from the attribute on its parameter struct
    enum class shader_kind_e : u32_t
    {
        PASS,           // compute, or raster without a parameter struct
        RASTER,         // [RasterPass]: drawn by the engine or a feature, state from the attribute
        POST_EFFECT,    // [PostEffect]: a fullscreen triangle in the post chain
        MATERIAL_CLASS, // [MaterialClass]: no code of its own, imported by the passes that shade materials
    };

    enum class blend_mode_e : u32_t
    {
        SOLID,
        TRANSPARENT_ALPHA,
        TRANSPARENT_ADD,
        TRANSPARENT_MULT,
    };

    constexpr u32_t PIPELINE_MAX_COLOR_TARGETS = 8;

    struct shader_pipeline_desc_t
    {
        u32_t has_fragment;
        u32_t color_count;
        u32_t color_formats[PIPELINE_MAX_COLOR_TARGETS];
        blend_mode_e blend; // the same for every colour target
        u32_t depth_attachment;
        u32_t depth_test;
        u32_t depth_write;
        u32_t depth_compare;
        u32_t cull_mode;
    };

    struct shader_header_t
    {
        u32_t magic = TAU_SHADER_MAGIC;
        u32_t version = TAU_SHADER_VERSION;
        bool is_compute;
        bool has_parameters;
        u32_t vert_spirv_size;
        u32_t frag_spirv_size;
        u32_t comp_spirv_size;
        u32_t target_format_count;
        u32_t pipeline_count;
    };

    struct shader_module_header_t
    {
        char name[64];
        u32_t size;
        shader_kind_e kind;
        blend_mode_e blend_mode;
        bool depth_write;
        bool depth_test;
        u32_t member_count;
    };

    enum class shader_member_type_e : u32_t
    {
        UNKNOWN,
        FLOAT,
        FLOAT2,
        FLOAT3,
        FLOAT4,
        INT,
        UINT,
        BOOL,
    };

    enum class shader_member_edit_e : u32_t
    {
        DEFAULT,
        HIDDEN,
        TEXTURE,
        SAMPLER,
        COLOR,
        ENUM,
    };

    constexpr u32_t SHADER_MEMBER_ENUM_NAMES_MAX = 256;
    constexpr u32_t SHADER_MEMBER_TOOLTIP_MAX = 192;

    struct shader_member_header_t
    {
        u32_t name_hash;
        u32_t offset;
        u32_t size;
        shader_member_type_e type;
        char name[64];

        shader_member_edit_e edit;

        f32 range_min;
        f32 range_max;

        char enum_names[SHADER_MEMBER_ENUM_NAMES_MAX];
        char tooltip[SHADER_MEMBER_TOOLTIP_MAX];
    };

} // namespace tau