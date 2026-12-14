#pragma once

#include "tau/asset.h"
#include "tau/assets/shader_format.h"
#include "tau/containers/flat_map.h"
#include "tau/defines.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/vulkan.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct TAU_ENGINE_API shader_member_t
    {
        std::string name;
        u32 offset = 0;
        u32 size = 0;
        shader_member_type_e type = shader_member_type_e::UNKNOWN;

        shader_member_edit_e edit = shader_member_edit_e::DEFAULT;
        f32 range_min = 0.0f;
        f32 range_max = 0.0f;
        std::string enum_names;
        std::string tooltip;

        bool has_range() const { return range_max > range_min; }
    };

    struct TAU_ENGINE_API shader_module_info_t
    {
        std::string name;
        u32 size = 0;
        flat_map_t<shader_member_t> members;
        // the fields' initialisers in the shader, `size` bytes; a new material starts from them
        std::vector<u8> defaults;
        // a material class's [RayAlpha] fields, bytes into the block (a float4's alpha), SHADER_NO_FIELD: none
        u32 ray_alpha_texture = SHADER_NO_FIELD;
        u32 ray_alpha_sampler = SHADER_NO_FIELD;
        u32 ray_alpha_scale = SHADER_NO_FIELD;

        shader_kind_e kind = shader_kind_e::PASS;
    };

    // one pipeline of a cooked shader
    struct shader_kernel_t
    {
        shader_kernel_header_t header = {};
        std::vector<u32> vert;
        std::vector<u32> frag;
        std::vector<u32> comp;
        // of its header and code: a rebuild only when it changed
        u64 content_hash = 0;
    };

    struct shader_file_t
    {
        shader_header_t header = {};
        shader_module_info_t module;
        std::vector<shader_kernel_t> kernels;
    };

    bool read_shader_file(const std::string& cooked_path, shader_file_t& out);
    // the file's bytes already read; `cooked_path` names it in errors
    bool parse_shader_file(const std::string& cooked_path, std::span<const u8> bytes, shader_file_t& out);

    struct TAU_ENGINE_API shader_t
    {
        static constexpr std::string_view type_key = "shader";

        // the first raster kernel's slot in renderer::pipelines (a post effect's); none for a material class
        renderer::pipelines::pipeline_h pipeline;

        // the parameter struct (material class, post effect, raster pass); size 0: none
        shader_module_info_t module;

        // the first raster kernel's colour targets
        std::vector<VkFormat> target_formats;

        shader_kind_e kind() const { return module.kind; }
        bool has_parameters() const { return module.size > 0; }
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<shader_t>
    {
        static std::optional<shader_t> load(const std::string& path, std::span<const u8> bytes);
        static void unload(shader_t& shader);
    };
} // namespace tau
