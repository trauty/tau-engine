#include "material.h"

#include "tau/asset.h"
#include "tau/assets/material_format.h"
#include "tau/assets/shader.h"
#include "tau/log.h"
#include "tau/render/materials.h"
#include "tau/rhi/context.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <vector>

namespace tau
{
    const char* domain_key(material_domain_e domain)
    {
        switch (domain)
        {
        case material_domain_e::OPAQUE: return "opaque";
        case material_domain_e::MASKED: return "masked";
        case material_domain_e::TRANSPARENT: return "transparent";
        case material_domain_e::DECAL: return "decal";
        }
        return "opaque";
    }

    material_domain_e domain_from_key(std::string_view key)
    {
        if (key == "masked") { return material_domain_e::MASKED; }
        if (key == "transparent") { return material_domain_e::TRANSPARENT; }
        if (key == "decal") { return material_domain_e::DECAL; }
        return material_domain_e::OPAQUE;
    }

    material_t::material_t(asset_t<shader_t> target_shader) : shader(target_shader)
    {
        const shader_t* layout = assets::get(target_shader);
        if (!layout)
        {
            TAU_LOG_ERROR("MATERIAL", "Cannot create material with null shader");
            return;
        }
        if (!layout->has_parameters())
        {
            TAU_LOG_WARN("MATERIAL", "'{}' has no parameter struct", layout->module.name);
        }
        data = layout->module.defaults;
        data.resize(layout->module.size, 0);
    }

    namespace
    {
        std::string join_member_names(const shader_t& shader)
        {
            std::string out;
            for (auto [hash, member] : shader.module.members)
            {
                if (!out.empty()) { out += ", "; }
                out += member.name.empty() ? "?" : member.name;
            }
            return out;
        }

        bool is_class(const material_t& mat)
        {
            const shader_t* s = assets::get(mat.shader);
            return s && (s->kind() == shader_kind_e::MATERIAL_CLASS || s->kind() == shader_kind_e::DECAL_CLASS);
        }

        bool is_decal_class(const shader_t* s) { return s && s->kind() == shader_kind_e::DECAL_CLASS; }

        // a 4-byte value as its member's type: JSON writes 8 for 8.0, a float member reads an integer's bits as ~0
        u32_t scalar_for_member(const material_t& mat, const cooked_property_t& prop, const void* data)
        {
            u32_t bits = 0;
            if (prop.data_size != 4) { return bits; }
            std::memcpy(&bits, data, 4);
            const shader_t* layout = assets::get(mat.shader);
            const shader_member_t* member = layout ? layout->module.members.find(prop.name_hash) : nullptr;
            if (!member) { return bits; }

            f32 f = 0.0f;
            std::memcpy(&f, &bits, 4);
            const bool is_float = prop.kind == cooked_value_e::F32 || prop.kind == cooked_value_e::F32_ARRAY;
            const f64 value = is_float                           ? static_cast<f64>(f)
                              : prop.kind == cooked_value_e::I32 ? static_cast<f64>(static_cast<i32>(bits))
                                                                 : static_cast<f64>(bits);
            switch (member->type)
            {
            case shader_member_type_e::FLOAT:
            {
                const f32 out = static_cast<f32>(value);
                std::memcpy(&bits, &out, 4);
                return bits;
            }
            case shader_member_type_e::INT: return static_cast<u32_t>(static_cast<i32>(value));
            case shader_member_type_e::UINT: return static_cast<u32_t>(std::max(value, 0.0));
            case shader_member_type_e::BOOL: return value != 0.0 ? 1u : 0u;
            default: return bits;
            }
        }
    } // namespace

    void material_t::changed()
    {
        if (row != ~0u) { renderer::materials::update(row, *this); }
    }

    bool material_t::has(u32_t name_hash) const
    {
        const shader_t* layout = assets::get(shader);
        return layout && layout->module.members.contains(name_hash);
    }

    bool material_t::get_raw(u32_t name_hash, void* out, u32_t size) const
    {
        const shader_t* layout = assets::get(shader);
        if (!layout) { return false; }
        const shader_member_t* member = layout->module.members.find(name_hash);
        if (!member || member->size != size || member->offset + size > data.size()) { return false; }
        std::memcpy(out, data.data() + member->offset, size);
        return true;
    }

    void material_t::set_raw(u32_t name_hash, const void* value, u32_t size)
    {
        const shader_t* layout = assets::get(shader);
        if (!layout) { return; }

        const shader_member_t* member = layout->module.members.find(name_hash);
        if (member == nullptr)
        {
            TAU_LOG_WARN("MATERIAL", "Property {} not found in '{}', it has: {}", name_hash, layout->module.name,
                         join_member_names(*layout));
            return;
        }
        if (size != member->size || member->offset + size > data.size())
        {
            TAU_LOG_ERROR("MATERIAL", "Size mismatch for '{}': expected {} bytes, got {}", member->name, member->size,
                          size);
            return;
        }

        std::memcpy(data.data() + member->offset, value, size);
        changed();
    }

    void material_t::set_texture(u32_t name_hash, asset_t<texture_t> texture)
    {
        if (!texture.is_valid())
        {
            clear_texture(name_hash);
            return;
        }

        textures[name_hash] = texture;
        // still loading: dep_changed() binds it once done (before the refresh, which binds it when ready by then)
        assets::notify(texture, this);
        refresh_texture(name_hash);
    }

    void material_t::clear_texture(u32_t name_hash)
    {
        if (!textures.find(name_hash)) { return; }

        textures.erase(name_hash);
        set_if_present<u32_t>(name_hash, renderer::BINDLESS_NULL_HANDLE);
    }

    void material_t::refresh_texture(u32_t name_hash)
    {
        const asset_t<texture_t>* bound = textures.find(name_hash);
        if (!bound) { return; }

        const texture_t* tex = assets::get(*bound);
        if (!tex) { tex = assets::get(assets::load<texture_t>(renderer::FALLBACK_TEXTURE_PATH)); }

        set<u32_t>(name_hash, tex ? tex->bindless_id : renderer::BINDLESS_NULL_HANDLE);
    }

    void material_t::set_domain(material_domain_e new_domain, f32 cutoff)
    {
        domain = new_domain;
        alpha_cutoff = cutoff;
        changed();
    }

    bool material_t::set_shader(asset_t<shader_t> new_shader)
    {
        const shader_t* next = assets::get(new_shader);
        if (!next || !next->has_parameters())
        {
            TAU_LOG_ERROR("MATERIAL", "'{}' cannot drive a material, it did not load or has no parameter struct",
                          assets::path_of(new_shader));
            return false;
        }
        if (new_shader == shader) { return true; }

        const shader_t* prev = assets::get(shader);
        const std::vector<u8> prev_data = data;

        shader = new_shader;
        // a decal class is the decal domain, nothing else is
        if (is_decal_class(next)) { domain = material_domain_e::DECAL; }
        else if (domain == material_domain_e::DECAL) { domain = material_domain_e::OPAQUE; }
        data = next->module.defaults;
        data.resize(next->module.size, 0);

        std::vector<u32_t> kept;
        for (const u32_t hash : authored_properties)
        {
            const shader_member_t* now = next->module.members.find(hash);
            const shader_member_t* before = prev ? prev->module.members.find(hash) : nullptr;
            if (!now || !before || now->type != before->type || now->edit != before->edit) { continue; }

            if (now->edit != shader_member_edit_e::TEXTURE)
            {
                if (before->offset + before->size > prev_data.size() || now->size != before->size) { continue; }
                std::memcpy(data.data() + now->offset, prev_data.data() + before->offset, now->size);
            }
            kept.push_back(hash);
        }
        authored_properties = std::move(kept);

        std::vector<u32_t> bound;
        for (auto [hash, texture] : textures) { bound.push_back(hash); }
        for (const u32_t hash : bound)
        {
            const shader_member_t* member = next->module.members.find(hash);
            if (member && member->edit == shader_member_edit_e::TEXTURE) { refresh_texture(hash); }
            else
            {
                textures.erase(hash);
            }
        }

        changed();
        return true;
    }

    std::optional<material_t> asset_loader_t<material_t>::load(const std::string& path, std::span<const u8_t> bytes)
    {
        std::string cooked_path = assets::cooked_path(get_type_id<material_t>(), path);
        if (bytes.size() < sizeof(material_header_t))
        {
            TAU_LOG_ERROR("MATERIAL", "Truncated material file: {}", cooked_path);
            return std::nullopt;
        }

        material_header_t header_data;
        std::memcpy(&header_data, bytes.data(), sizeof(header_data));
        const material_header_t* header = &header_data;
        if (header->magic != TAU_MATERIAL_MAGIC)
        {
            TAU_LOG_ERROR("MATERIAL", "Invalid material magic in: {}", cooked_path);
            return std::nullopt;
        }

        if (header->version != TAU_MATERIAL_VERSION)
        {
            TAU_LOG_ERROR("MATERIAL", "Unsupported material version {} (engine expects {}), recook: {}",
                          header->version, TAU_MATERIAL_VERSION, cooked_path);
            return std::nullopt;
        }

        u32_t offset = sizeof(material_header_t);

        if (offset + header->shader_path_length > bytes.size())
        {
            TAU_LOG_ERROR("MATERIAL", "Truncated shader path in: {}", cooked_path);
            return std::nullopt;
        }
        std::string shader_path(reinterpret_cast<const char*>(bytes.data() + offset), header->shader_path_length);
        offset += header->shader_path_length;

        shader_path = assets::resolve(header->shader_guid, shader_path);

        // failed shader still has a slot
        const asset_t<shader_t> shader = assets::load<shader_t>(shader_path);
        if (!assets::get(shader))
        {
            TAU_LOG_ERROR("MATERIAL", "Shader '{}' did not load, so this material cannot be built", shader_path);
            return std::nullopt;
        }

        material_t mat(shader);
        mat.domain = header->domain <= static_cast<u32_t>(material_domain_e::DECAL)
                         ? static_cast<material_domain_e>(header->domain)
                         : material_domain_e::OPAQUE;
        if (is_decal_class(assets::get(shader))) { mat.domain = material_domain_e::DECAL; }
        else if (mat.domain == material_domain_e::DECAL) { mat.domain = material_domain_e::OPAQUE; }
        mat.alpha_cutoff = header->alpha_cutoff;
        mat.double_sided = header->double_sided != 0;

        for (u32_t i = 0; i < header->texture_count; i++)
        {
            if (offset + sizeof(cooked_texture_bind_t) > bytes.size())
            {
                TAU_LOG_ERROR("MATERIAL", "Truncated texture bind in: {}", cooked_path);
                return std::nullopt;
            }
            cooked_texture_bind_t bind;
            std::memcpy(&bind, bytes.data() + offset, sizeof(bind));
            const cooked_texture_bind_t* tex_bind = &bind;
            offset += sizeof(cooked_texture_bind_t);

            if (offset + tex_bind->path_length > bytes.size())
            {
                TAU_LOG_ERROR("MATERIAL", "Truncated texture path in: {}", cooked_path);
                return std::nullopt;
            }
            std::string tex_path(reinterpret_cast<const char*>(bytes.data() + offset), tex_bind->path_length);
            offset += tex_bind->path_length;

            tex_path = assets::resolve(tex_bind->guid, tex_path);

            // the fallback until it is loaded, dep_changed() binds it then
            mat.set_texture(tex_bind->name_hash, assets::load_ref<texture_t>(tex_path));

            // the file named it, so it is authored: save_material writes only authored entries
            mat.authored_properties.push_back(tex_bind->name_hash);
        }

        for (u32_t i = 0; i < header->sampler_count; i++)
        {
            if (offset + sizeof(cooked_sampler_bind_t) > bytes.size())
            {
                TAU_LOG_ERROR("MATERIAL", "Truncated sampler bind in: {}", cooked_path);
                return std::nullopt;
            }
            const cooked_sampler_bind_t* smp_bind =
                reinterpret_cast<const cooked_sampler_bind_t*>(bytes.data() + offset);
            offset += sizeof(cooked_sampler_bind_t);

            mat.set_sampler(smp_bind->name_hash, static_cast<sampler_type_e>(smp_bind->sampler_value));
            mat.authored_properties.push_back(smp_bind->name_hash);
        }

        for (u32_t i = 0; i < header->property_count; i++)
        {
            if (offset + sizeof(cooked_property_t) > bytes.size())
            {
                TAU_LOG_ERROR("MATERIAL", "Truncated property in: {}", cooked_path);
                return std::nullopt;
            }
            const cooked_property_t* prop = reinterpret_cast<const cooked_property_t*>(bytes.data() + offset);
            offset += sizeof(cooked_property_t);

            if (offset + prop->data_size > bytes.size())
            {
                TAU_LOG_ERROR("MATERIAL", "Truncated property data in: {}", cooked_path);
                return std::nullopt;
            }
            const u32_t value = scalar_for_member(mat, *prop, bytes.data() + offset);
            mat.set_raw(prop->name_hash,
                        prop->data_size == 4 ? static_cast<const void*>(&value) : bytes.data() + offset,
                        prop->data_size);
            mat.authored_properties.push_back(prop->name_hash);
            offset += prop->data_size;
        }

        // scene materials only: instances name them by row
        if (is_class(mat)) { mat.row = renderer::materials::add(mat); }
        return mat;
    }

    void asset_loader_t<material_t>::unload(material_t& mat)
    {
        if (mat.row != ~0u) { renderer::materials::remove(mat.row); }
        mat.row = ~0u;
        mat.data.clear();
        mat.textures.clear();
    }

    void asset_loader_t<material_t>::deps(const material_t& mat, std::vector<asset_handle_t>& out)
    {
        out.push_back(mat.shader);
        for (const auto [name_hash, texture] : mat.textures) { out.push_back(texture); }
    }

    asset_dep_e asset_loader_t<material_t>::dep_changed(material_t& mat, asset_handle_t dep)
    {
        // data blob follows shader layout, may move on shader change
        if (dep == mat.shader) { return asset_dep_e::RELOAD; }

        std::vector<u32_t> slots;
        for (const auto [name_hash, texture] : mat.textures)
        {
            if (texture == dep) { slots.push_back(name_hash); }
        }
        for (const u32_t name_hash : slots) { mat.refresh_texture(name_hash); }

        return asset_dep_e::KEEP;
    }
} // namespace tau
