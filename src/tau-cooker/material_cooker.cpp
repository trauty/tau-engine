#include "material_cooker.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/material_format.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/os.h"

#include "json/json.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

namespace tau::cooker::material
{
    namespace
    {
        using json = nlohmann::json;

        // a wrong type in a hand edited .mat is a cook error naming the key, never a throw
        bool well_typed(const json& mat, const std::string& owner)
        {
            bool ok = true;
            const auto expect = [&](const std::string& key, const json& value, bool good, const char* want)
            {
                if (good) { return; }
                TAU_LOG_ERROR("MATERIAL_COOKER", "'{}' in {} must be {}, not {}", key, owner, want, value.type_name());
                ok = false;
            };
            const auto single = [&](const char* key, bool (*is)(const json&), const char* want)
            {
                const auto it = mat.find(key);
                if (it != mat.end()) { expect(key, *it, is(*it), want); }
            };
            const auto map_of = [&](const char* key, bool (*is)(const json&), const char* want)
            {
                const auto it = mat.find(key);
                if (it == mat.end()) { return; }
                if (!it->is_object())
                {
                    expect(key, *it, false, "an object");
                    return;
                }
                for (const auto& [name, value] : it->items())
                {
                    expect(std::string(key) + "." + name, value, is(value), want);
                }
            };

            const auto is_string = [](const json& v) { return v.is_string(); };
            single("shader", is_string, "a path");
            single("shader_guid", is_string, "a guid");
            single("domain", is_string, "a domain name");
            single("alpha_cutoff", [](const json& v) { return v.is_number(); }, "a number");
            single("double_sided", [](const json& v) { return v.is_boolean(); }, "true or false");
            map_of("textures", is_string, "a path");
            map_of("texture_guids", is_string, "a guid");
            map_of("samplers", [](const json& v) { return v.is_number_unsigned(); }, "a sampler number");
            map_of(
                "properties",
                [](const json& v)
                {
                    const auto number = [](const json& e) { return e.is_number(); };
                    return v.is_number() || v.is_boolean() || (v.is_array() && std::all_of(v.begin(), v.end(), number));
                },
                "a number, true / false or a list of numbers");
            return ok;
        }

        void append(std::string& out, const void* data, std::size_t size)
        { out.append(static_cast<const char*>(data), size); }
    } // namespace

    bool cook_material(const std::string& input_path, const std::string& output_path)
    {
        TAU_LOG_INFO("MATERIAL_COOKER", "Cooking material: {} -> {}", input_path, output_path);

        std::ifstream file(input_path);
        if (!file.is_open())
        {
            TAU_LOG_ERROR("MATERIAL_COOKER", "Failed to open material file: {}", input_path);
            return false;
        }

        const json mat_json = json::parse(file, nullptr, false);
        if (mat_json.is_discarded() || !mat_json.is_object())
        {
            TAU_LOG_ERROR("MATERIAL_COOKER", "Material file is not valid JSON: {}", input_path);
            return false;
        }

        return write_material(mat_json, output_path, input_path);
    }

    bool write_material(const json& mat_json, const std::string& output_path, const std::string& owner)
    {
        if (!well_typed(mat_json, owner)) { return false; }

        std::string shader_path = mat_json.value("shader", "");

        // a recorded guid is the real reference, resolve it to where the shader lives now
        // without one (a hand written .mat) name it by path
        asset_guid_t shader_guid = tau::assets::parse_guid(mat_json.value("shader_guid", std::string{}));
        if (shader_guid == 0) { shader_guid = tau::assets::guid_of(shader_path); }
        else
        {
            shader_path = tau::assets::resolve(shader_guid, shader_path);
        }

        std::string prop_blob;
        u32_t encoded_property_count = 0;

        const json no_map = json::object();
        const json& properties = mat_json.contains("properties") ? mat_json["properties"] : no_map;
        const json& textures = mat_json.contains("textures") ? mat_json["textures"] : no_map;
        const json& texture_guids = mat_json.contains("texture_guids") ? mat_json["texture_guids"] : no_map;
        const json& samplers = mat_json.contains("samplers") ? mat_json["samplers"] : no_map;

        for (const auto& [prop_name, prop_val] : properties.items())
        {
            cooked_property_t prop;
            prop.name_hash = tau::hash_string(prop_name);

            if (prop_val.is_number_float())
            {
                const f32 val = prop_val.get<f32>();
                prop.data_size = sizeof(f32);
                prop.kind = cooked_value_e::F32;
                append(prop_blob, &prop, sizeof(cooked_property_t));
                append(prop_blob, &val, sizeof(f32));
            }
            else if (prop_val.is_boolean())
            {
                const u32_t val = prop_val.get<bool>() ? 1u : 0u;
                prop.data_size = sizeof(u32_t);
                prop.kind = cooked_value_e::BOOL;
                append(prop_blob, &prop, sizeof(cooked_property_t));
                append(prop_blob, &val, sizeof(u32_t));
            }
            else if (prop_val.is_number_unsigned())
            {
                const u32_t val = prop_val.get<u32_t>();
                prop.data_size = sizeof(u32_t);
                prop.kind = cooked_value_e::U32;
                append(prop_blob, &prop, sizeof(cooked_property_t));
                append(prop_blob, &val, sizeof(u32_t));
            }
            else if (prop_val.is_number_integer())
            {
                const i32 val = prop_val.get<i32>();
                prop.data_size = sizeof(i32);
                prop.kind = cooked_value_e::I32;
                append(prop_blob, &prop, sizeof(cooked_property_t));
                append(prop_blob, &val, sizeof(i32));
            }
            else
            {
                std::vector<f32> val_array;
                for (const auto& val : prop_val) { val_array.push_back(val.get<f32>()); }

                prop.data_size = static_cast<u32_t>(val_array.size() * sizeof(f32));
                prop.kind = cooked_value_e::F32_ARRAY;
                append(prop_blob, &prop, sizeof(cooked_property_t));
                append(prop_blob, val_array.data(), prop.data_size);
            }

            encoded_property_count++;
        }

        // zeroed first: its tail padding goes to disk, two cooks write the same bytes
        material_header_t header;
        std::memset(&header, 0, sizeof(header));
        header.magic = TAU_MATERIAL_MAGIC;
        header.version = TAU_MATERIAL_VERSION;
        header.shader_guid = shader_guid;
        header.shader_path_length = static_cast<u32_t>(shader_path.size());
        header.texture_count = static_cast<u32_t>(textures.size());
        header.sampler_count = static_cast<u32_t>(samplers.size());
        header.property_count = encoded_property_count;
        header.domain = static_cast<u32_t>(domain_from_key(mat_json.value("domain", std::string("opaque"))));
        header.alpha_cutoff = mat_json.value("alpha_cutoff", 0.5f);
        header.double_sided = mat_json.value("double_sided", false) ? 1u : 0u;

        std::string out;
        append(out, &header, sizeof(material_header_t));
        out += shader_path;

        for (const auto& [tex_name, tex_path_json] : textures.items())
        {
            std::string tex_path = tex_path_json.get<std::string>();

            asset_guid_t tex_guid = tau::assets::parse_guid(texture_guids.value(tex_name, std::string{}));
            if (tex_guid == 0) { tex_guid = tau::assets::guid_of(tex_path); }
            else
            {
                tex_path = tau::assets::resolve(tex_guid, tex_path);
            }

            cooked_texture_bind_t tex_bind;
            tex_bind.name_hash = tau::hash_string(tex_name);
            tex_bind.path_length = static_cast<u32_t>(tex_path.size());
            tex_bind.guid = tex_guid;

            append(out, &tex_bind, sizeof(cooked_texture_bind_t));
            out += tex_path;
        }

        for (const auto& [smp_name, smp_val] : samplers.items())
        {
            cooked_sampler_bind_t smp_bind;
            smp_bind.name_hash = tau::hash_string(smp_name);
            smp_bind.sampler_value = smp_val.get<u32_t>();

            append(out, &smp_bind, sizeof(cooked_sampler_bind_t));
        }

        out += prop_blob;
        return os::write_file_atomic(output_path, out);
    }
} // namespace tau::cooker::material
