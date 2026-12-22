#pragma once

#include "tau/defines.h"
namespace tau
{
    constexpr u32 TAU_SHADER_MAGIC = 0x44485354; // "TSHD"
    constexpr u32 TAU_SHADER_VERSION = 16;

    // what a cooked shader is, from the attribute on its parameter struct
    enum class shader_kind_e : u32
    {
        PASS,           // kernels only, no parameter struct a material carries
        HDR_EFFECT,     // [HdrEffect]: a fullscreen triangle on the HDR before the tonemap (tau_post.slang)
        MATERIAL_CLASS, // [MaterialClass]: no code of its own, imported by the passes that shade materials
        DECAL_CLASS,    // [DecalClass]: the parameters of decal materials, read by the decal code
        DISPLAY_EFFECT, // [DisplayEffect]: a fullscreen triangle on the encoded image after the tonemap
        PARTICLE_CLASS, // [ParticleClass]: no code of its own, imported by the particle passes
    };

    // a parameter struct other passes read, no kernels in its own file
    constexpr bool is_class_kind(shader_kind_e kind)
    {
        return kind == shader_kind_e::MATERIAL_CLASS || kind == shader_kind_e::DECAL_CLASS ||
               kind == shader_kind_e::PARTICLE_CLASS;
    }

    enum class blend_mode_e : u32
    {
        SOLID,
        TRANSPARENT_ALPHA,
        TRANSPARENT_ADD,
        TRANSPARENT_MULT,
        // dual source: dst = src0 + dst x src1 (premultiplied colour, per-channel transmittance), alpha: dst x src1
        TRANSPARENT_DUAL,
        // dst = src0 + dst x (1 - alpha)
        TRANSPARENT_PREMULTIPLIED,
        // the same over the image: its alpha keeps the share of it still seen, dst x (1 - alpha)
        TRANSPARENT_LAYER,
    };

    // DYNAMIC: set per draw (pipelines::set_raster)
    enum class cull_mode_e : u32
    {
        NONE,
        BACK,
        FRONT,
        DYNAMIC,
    };

    enum class kernel_kind_e : u32
    {
        COMPUTE,
        RASTER,
    };

    constexpr u32 PIPELINE_MAX_COLOR_TARGETS = 8;
    constexpr u32 SHADER_NAME_MAX = 64;
    // an entry's compile-time switches: its bool `let` parameters, one kernel per combination (x the classes)
    // 5: 32 combinations, a cold driver build per entry stays within seconds
    constexpr u32 SHADER_SWITCHES_MAX = 5;
    constexpr u32 SHADER_SWITCH_NAMES_MAX = 128;

    // the fallbacks a kernel is cooked for (tau_tier.slang); a device's tier: the ones it needs
    constexpr u32 SHADER_TIER_SOFTWARE_RAYS = 1;
    constexpr u32 SHADER_TIER_VERTEX_RASTER = 2;
    constexpr u32 SHADER_TIER_COUNT = 4;

    // one pipeline: a compute entry, or a vertex or mesh entry with an optional fragment entry
    struct shader_kernel_header_t
    {
        // the compute or fragment entry (the vertex / mesh entry for a depth-only pipeline)
        char entry[SHADER_NAME_MAX];
        // the pipeline's name: the entry plus _switch for every switch on
        char name[SHADER_NAME_MAX];
        // the entry's switches in declaration order, lowercase, space-separated; bit i of `switches` is the i-th
        char switch_names[SHADER_SWITCH_NAMES_MAX];
        u32 switches;
        // the material class a generic entry was specialised for, empty: none
        char class_name[SHADER_NAME_MAX];
        // entry names inside the SPIR-V (specialised entries are renamed by the compiler)
        char vert_name[SHADER_NAME_MAX];
        char frag_name[SHADER_NAME_MAX];
        char comp_name[SHADER_NAME_MAX];
        kernel_kind_e kind;
        // raster: the geometry stage (vert_name, vert_words) is a mesh shader
        u32 mesh;
        // SHADER_TIER_* bits
        u32 tier;
        // bit d: its entry, switches and class take this kernel on a device of tier d
        u32 tiers;
        u32 color_count;
        u32 color_formats[PIPELINE_MAX_COLOR_TARGETS];
        blend_mode_e blend; // the same for every colour target
        u32 depth_attachment;
        u32 depth_test;
        u32 depth_write;
        u32 depth_compare;
        u32 depth_clamp;
        u32 depth_format;
        cull_mode_e cull;
        u32 vert_words;
        u32 frag_words;
        u32 comp_words;
    };

    // header, the parameter module when has_parameters, then per kernel its header and SPIR-V (vert, frag, comp)
    struct shader_header_t
    {
        u32 magic = TAU_SHADER_MAGIC;
        u32 version = TAU_SHADER_VERSION;
        u32 has_parameters;
        u32 kernel_count;
    };

    // a parameter field's offset that names no field
    constexpr u32 SHADER_NO_FIELD = ~0u;

    struct shader_module_header_t
    {
        char name[64];
        u32 size;
        shader_kind_e kind;
        u32 member_count;
        // the [RayAlpha] fields' offsets (a float4's: its alpha), SHADER_NO_FIELD: none
        u32 ray_alpha_texture;
        u32 ray_alpha_sampler;
        u32 ray_alpha_scale;
    };

    enum class shader_member_type_e : u32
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

    enum class shader_member_edit_e : u32
    {
        DEFAULT,
        HIDDEN,
        TEXTURE,
        SAMPLER,
        COLOR,
        ENUM,
    };

    constexpr u32 SHADER_MEMBER_ENUM_NAMES_MAX = 256;
    constexpr u32 SHADER_MEMBER_TOOLTIP_MAX = 192;

    struct shader_member_header_t
    {
        u32 name_hash;
        u32 offset;
        u32 size;
        shader_member_type_e type;
        char name[64];

        shader_member_edit_e edit;

        f32 range_min;
        f32 range_max;

        char enum_names[SHADER_MEMBER_ENUM_NAMES_MAX];
        char tooltip[SHADER_MEMBER_TOOLTIP_MAX];
    };

} // namespace tau