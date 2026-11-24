#pragma once

#include "tau/asset.h"
#include "tau/assets/shader_format.h"
#include "tau/containers/flat_map.h"
#include "tau/defines.h"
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
        u32_t offset = 0;
        u32_t size = 0;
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
        u32_t size;
        flat_map_t<shader_member_t> members;
        // the fields' initialisers in the shader, `size` bytes; a new material starts from them
        std::vector<u8_t> defaults;

        shader_kind_e kind = shader_kind_e::PASS;
        blend_mode_e blend_mode = blend_mode_e::SOLID;
        bool depth_write = true;
        bool depth_test = true;
    };

    struct shader_file_t
    {
        shader_header_t header = {};
        std::vector<VkFormat> target_formats;
        shader_module_info_t module;
        std::vector<shader_pipeline_desc_t> pipelines;
        std::vector<u32_t> vert_spirv;
        std::vector<u32_t> frag_spirv;
        std::vector<u32_t> comp_spirv;
        u64_t content_hash = 0;
    };

    bool read_shader_file(const std::string& cooked_path, shader_file_t& out);
    // the file's bytes already read; `cooked_path` names it in errors
    bool parse_shader_file(const std::string& cooked_path, std::span<const u8_t> bytes, shader_file_t& out);

    struct TAU_ENGINE_API shader_t
    {
        static constexpr std::string_view type_key = "shader";

        // owned by renderer::pipelines; none for a material class
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

        // the parameter struct (material class, post effect, raster pass); size 0: none
        shader_module_info_t module;

        bool is_compute = false;
        std::vector<VkFormat> target_formats;

        shader_kind_e kind() const { return module.kind; }
        bool has_parameters() const { return module.size > 0; }
        bool ready() const { return pipeline_layout != VK_NULL_HANDLE; }
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<shader_t>
    {
        static std::optional<shader_t> load(const std::string& path, std::span<const u8_t> bytes);
        static void unload(shader_t& shader);
    };
} // namespace tau
