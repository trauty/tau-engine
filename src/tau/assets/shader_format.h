#pragma once

#include "tau/defines.h"
namespace tau
{
    constexpr u32_t TAU_SHADER_MAGIC = 0x44485354; // "TSHD"
    constexpr u32_t TAU_SHADER_VERSION = 13;

    // what a cooked shader is, from the attribute on its parameter struct
    enum class shader_kind_e : u32_t
    {
        PASS,           // kernels only, no parameter struct a material carries
        HDR_EFFECT,     // [HdrEffect]: a fullscreen triangle on the HDR before the tonemap (tau_post.slang)
        MATERIAL_CLASS, // [MaterialClass]: no code of its own, imported by the passes that shade materials
        DECAL_CLASS,    // [DecalClass]: the parameters of decal materials, read by the decal code
        DISPLAY_EFFECT, // [DisplayEffect]: a fullscreen triangle on the encoded image after the tonemap
    };

    enum class blend_mode_e : u32_t
    {
        SOLID,
        TRANSPARENT_ALPHA,
        TRANSPARENT_ADD,
        TRANSPARENT_MULT,
        // dual source: dst = src0 + dst x src1 (premultiplied colour, per-channel transmittance), alpha kept
        TRANSPARENT_DUAL,
    };

    // DYNAMIC: set per draw (pipelines::set_raster)
    enum class cull_mode_e : u32_t
    {
        NONE,
        BACK,
        FRONT,
        DYNAMIC,
    };

    enum class kernel_kind_e : u32_t
    {
        COMPUTE,
        RASTER,
    };

    constexpr u32_t PIPELINE_MAX_COLOR_TARGETS = 8;
    constexpr u32_t SHADER_NAME_MAX = 64;

    // one pipeline: a compute entry, or a vertex or mesh entry with an optional fragment entry
    struct shader_kernel_header_t
    {
        // the compute or fragment entry (the vertex / mesh entry for a depth-only pipeline); the pipeline's name
        char entry[SHADER_NAME_MAX];
        // the material class a generic entry was specialised for, empty: none
        char class_name[SHADER_NAME_MAX];
        // entry names inside the SPIR-V (specialised entries are renamed by the compiler)
        char vert_name[SHADER_NAME_MAX];
        char frag_name[SHADER_NAME_MAX];
        char comp_name[SHADER_NAME_MAX];
        kernel_kind_e kind;
        // raster: the geometry stage (vert_name, vert_words) is a mesh shader
        u32_t mesh;
        u32_t color_count;
        u32_t color_formats[PIPELINE_MAX_COLOR_TARGETS];
        blend_mode_e blend; // the same for every colour target
        u32_t depth_attachment;
        u32_t depth_test;
        u32_t depth_write;
        u32_t depth_compare;
        u32_t depth_clamp;
        u32_t depth_format;
        cull_mode_e cull;
        u32_t vert_words;
        u32_t frag_words;
        u32_t comp_words;
    };

    // header, the parameter module when has_parameters, then per kernel its header and SPIR-V (vert, frag, comp)
    struct shader_header_t
    {
        u32_t magic = TAU_SHADER_MAGIC;
        u32_t version = TAU_SHADER_VERSION;
        u32_t has_parameters;
        u32_t kernel_count;
    };

    struct shader_module_header_t
    {
        char name[64];
        u32_t size;
        shader_kind_e kind;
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