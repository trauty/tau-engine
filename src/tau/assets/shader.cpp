#include "shader.h"

#include "tau/asset.h"
#include "tau/assets/shader_format.h"
#include "tau/bytes.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/swapchain.h"
#include "tau/vfs.h"

#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    namespace
    {
        // the cooker writes them with snprintf: a corrupt file may not end them
        template <size_t N>
        void terminate(char (&text)[N])
        { text[N - 1] = '\0'; }
    } // namespace

    bool read_shader_file(const std::string& cooked_path, shader_file_t& out)
    {
        const std::optional<std::vector<u8>> bytes = vfs::read_bytes(cooked_path);
        if (!bytes)
        {
            TAU_LOG_ERROR("SHADER", "Shader not found: {}", cooked_path);
            return false;
        }
        return parse_shader_file(cooked_path, *bytes, out);
    }

    bool parse_shader_file(const std::string& cooked_path, std::span<const u8> bytes, shader_file_t& out)
    {
        byte_reader_t r{bytes};
        r.read(out.header);
        if (!r.ok || out.header.magic != TAU_SHADER_MAGIC)
        {
            TAU_LOG_ERROR("SHADER", "Invalid .taushader file: {}", cooked_path);
            return false;
        }
        if (out.header.version != TAU_SHADER_VERSION)
        {
            TAU_LOG_ERROR("SHADER", "Unsupported .taushader version {} (engine expects {}), recook: {}",
                          out.header.version, TAU_SHADER_VERSION, cooked_path);
            return false;
        }

        if (out.header.has_parameters)
        {
            shader_module_header_t mod_header = r.read<shader_module_header_t>();
            terminate(mod_header.name);

            out.module = {.name = mod_header.name,
                          .size = mod_header.size,
                          .ray_alpha_texture = mod_header.ray_alpha_texture,
                          .ray_alpha_sampler = mod_header.ray_alpha_sampler,
                          .ray_alpha_scale = mod_header.ray_alpha_scale,
                          .kind = mod_header.kind};
            for (u32 j = 0; j < mod_header.member_count && r.ok; j++)
            {
                shader_member_header_t m = r.read<shader_member_header_t>();
                terminate(m.name);
                terminate(m.enum_names);
                terminate(m.tooltip);
                out.module.members[m.name_hash] = {m.name,      m.offset,    m.size,       m.type,   m.edit,
                                                   m.range_min, m.range_max, m.enum_names, m.tooltip};
            }
            out.module.defaults = r.array<u8>(mod_header.size);
        }

        if (r.fits(out.header.kernel_count, sizeof(shader_kernel_header_t)))
        {
            out.kernels.resize(out.header.kernel_count);
        }
        for (shader_kernel_t& k : out.kernels)
        {
            if (!r.ok) { break; }
            const u64 start = r.at;
            r.read(k.header);
            for (char* name : {k.header.entry, k.header.name, k.header.class_name, k.header.vert_name,
                               k.header.frag_name, k.header.comp_name})
            {
                name[SHADER_NAME_MAX - 1] = '\0';
            }
            k.header.switch_names[SHADER_SWITCH_NAMES_MAX - 1] = '\0';
            if (k.header.color_count > PIPELINE_MAX_COLOR_TARGETS) { r.fail(); }
            k.vert = r.array<u32>(k.header.vert_words);
            k.frag = r.array<u32>(k.header.frag_words);
            k.comp = r.array<u32>(k.header.comp_words);
            if (r.ok)
            {
                k.content_hash =
                    hash_string64(std::string_view(reinterpret_cast<const char*>(bytes.data() + start), r.at - start));
            }
        }

        if (!r.ok)
        {
            TAU_LOG_ERROR("SHADER", "Truncated .taushader file: {}", cooked_path);
            return false;
        }
        return true;
    }

    std::optional<shader_t> tau::asset_loader_t<shader_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        shader_file_t file;
        if (!parse_shader_file(path, bytes, file)) { return std::nullopt; }

        shader_t shader;
        shader.module = std::move(file.module);
        for (const shader_kernel_t& k : file.kernels)
        {
            if (k.header.kind != kernel_kind_e::RASTER) { continue; }
            for (u32 i = 0; i < k.header.color_count; i++)
            {
                const VkFormat f = static_cast<VkFormat>(k.header.color_formats[i]);
                shader.target_formats.push_back(f == VK_FORMAT_UNDEFINED ? renderer::swapchain::state().format : f);
            }
            break;
        }

        // a class is source the shading passes import: its layout only
        if (shader.kind() == shader_kind_e::MATERIAL_CLASS || shader.kind() == shader_kind_e::DECAL_CLASS)
        {
            return shader;
        }

        // built at startup
        shader.pipeline = renderer::pipelines::acquire(path, file);
        if (!shader.pipeline.valid())
        {
            TAU_LOG_ERROR("SHADER", "No pipeline for shader {}", path);
            return std::nullopt;
        }
        return shader;
    }

    // pipelines stay in renderer::pipelines
    void asset_loader_t<shader_t>::unload(shader_t& shader) { shader.pipeline = {}; }
} // namespace tau