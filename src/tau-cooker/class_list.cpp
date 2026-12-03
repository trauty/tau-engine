#include "class_list.h"

#include "tau/asset_sources.h"
#include "tau/assets/class_list_format.h"
#include "tau/log.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <vector>

namespace tau::cooker::classes
{
    namespace
    {
        namespace fs = std::filesystem;

        std::string read_text(const fs::path& path)
        {
            std::ifstream file(path, std::ios::binary);
            return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        }

        // comments blanked, so a commented out attribute is no class
        std::string strip_comments(const std::string& text)
        {
            std::string out = text;
            for (std::size_t i = 0; i + 1 < out.size(); i++)
            {
                if (out[i] == '/' && out[i + 1] == '/')
                {
                    while (i < out.size() && out[i] != '\n') { out[i++] = ' '; }
                }
                else if (out[i] == '/' && out[i + 1] == '*')
                {
                    while (i + 1 < out.size() && !(out[i] == '*' && out[i + 1] == '/'))
                    {
                        if (out[i] != '\n') { out[i] = ' '; }
                        i++;
                    }
                    if (i + 1 < out.size()) { out[i] = out[i + 1] = ' '; }
                }
            }
            return out;
        }

        // the struct after [MaterialClass] (empty: none) and whether it names IShadedClass among its interfaces
        std::string class_name_in(const std::string& text, bool& shaded)
        {
            static const std::regex pattern(
                R"(\[\s*MaterialClass\s*\][^;{]*?\bstruct\s+([A-Za-z_]\w*)\s*(?::([^{;]*))?)");
            static const std::regex shaded_pattern(R"(\bIShadedClass\b)");
            std::smatch match;
            const std::string code = strip_comments(text);
            if (!std::regex_search(code, match, pattern))
            {
                shaded = false;
                return {};
            }
            const std::string bases = match[2].str();
            shaded = std::regex_search(bases, shaded_pattern);
            return match[1].str();
        }

        // ns: the vfs scheme the dir's assets live under
        void scan(const std::string& dir, std::string_view ns, std::vector<class_t>& out)
        {
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) { return; }

            std::vector<class_t> found;
            for (fs::recursive_directory_iterator it(dir, ec), end; it != end; it.increment(ec))
            {
                if (ec || !it->is_regular_file(ec) || it->path().extension() != ".slang") { continue; }

                bool shaded = false;
                const std::string name = class_name_in(read_text(it->path()), shaded);
                if (name.empty()) { continue; }

                const std::string source = it->path().generic_string();
                found.push_back({
                    .source = source,
                    .vfs_path = vfs::asset_path(ns, fs::relative(it->path(), dir, ec).generic_string()),
                    .name = name,
                    .module = it->path().stem().string(),
                    .guid = asset_sources::find_or_create_guid(source),
                    .shaded = shaded,
                });
            }

            std::sort(found.begin(), found.end(),
                      [](const class_t& a, const class_t& b) { return a.vfs_path < b.vfs_path; });
            out.insert(out.end(), found.begin(), found.end());
        }

        bool write_if_changed(const std::string& path, const std::string& bytes)
        {
            std::error_code ec;
            if (fs::exists(path, ec) && read_text(path) == bytes) { return false; }

            fs::create_directories(fs::path(path).parent_path(), ec);
            std::ofstream out(path, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            return true;
        }

        template <std::size_t N>
        void copy_into(char (&dst)[N], const std::string& src)
        { std::snprintf(dst, N, "%s", src.c_str()); }
    } // namespace

    bool discover(const cook_env_t& env, std::vector<class_t>& out)
    {
        out.clear();
        for (const std::string& dir : env.include_dirs) { scan(dir, vfs::ENGINE_NS, out); }
        for (const std::string& dir : env.input_dirs) { scan(dir, env.name_space, out); }

        bool ok = true;
        if (out.size() > TAU_MATERIAL_CLASS_MAX)
        {
            TAU_LOG_ERROR("CLASS_LIST",
                          "{} material classes, at most {}: merge some, variation goes through parameters", out.size(),
                          TAU_MATERIAL_CLASS_MAX);
            ok = false;
        }

        // one module imports every class
        for (std::size_t i = 0; i < out.size(); i++)
        {
            for (std::size_t j = i + 1; j < out.size(); j++)
            {
                if (out[i].name == out[j].name || out[i].module == out[j].module)
                {
                    TAU_LOG_ERROR("CLASS_LIST", "{} and {} share a struct or file name: rename one", out[i].vfs_path,
                                  out[j].vfs_path);
                    ok = false;
                }
            }
        }

        for (std::size_t i = 0; i < out.size(); i++)
        {
            TAU_LOG_DEBUG("CLASS_LIST", "class {}: {} ({}){}", i, out[i].name, out[i].vfs_path,
                          out[i].shaded ? ", shaded" : "");
        }
        return ok;
    }

    bool write_module(const std::vector<class_t>& classes, const std::string& path)
    {
        std::string text = "// generated by the cooker from the material class list\n";
        text += "module " + std::string(CLASS_MODULE_NAME) + ";\n\n__exported import tau_material;\n";
        for (const class_t& c : classes) { text += "__exported import " + c.module + ";\n"; }

        text += "\npublic static const uint MATERIAL_CLASS_COUNT = " + std::to_string(classes.size()) + ";\n";
        u32_t shaded = 0;
        for (std::size_t i = 0; i < classes.size(); i++) { shaded |= classes[i].shaded ? 1u << i : 0u; }
        text += "// bit per class: an IShadedClass, lit by its own shade()\n";
        text += "public static const uint MATERIAL_CLASS_SHADED = " + std::to_string(shaded) + "u;\n";

        auto cases = [&](const char* call, const char* fallback)
        {
            std::string body = "    switch (cls)\n    {\n";
            for (std::size_t i = 0; i < classes.size(); i++)
            {
                body += "    case " + std::to_string(i) + ": return load_material<" + classes[i].name + ">(block)." +
                        call + ";\n";
            }
            body += "    default: return " + std::string(fallback) + ";\n    }\n";
            return body;
        };

        text += "\n// the material's class at `block`, bytes into the material heap\n";
        text += "public MaterialSample any_surface<L : ITexLookup>(uint cls, uint block, SurfaceInput s, L tex)\n{\n" +
                cases("surface(s, tex)", "material_sample(s)") + "}\n";
        text += "\npublic float any_alpha<L : ITexLookup>(uint cls, uint block, float2 uv, L tex)\n{\n" +
                cases("alpha(uv, tex)", "1.0f") + "}\n";

        text += "\npublic bool class_shaded(uint cls)\n{ return cls < 32u && ((MATERIAL_CLASS_SHADED >> cls) & 1u) != "
                "0u; }\n";
        text += "\n// a shaded class's shade(); any other class the engine's model\n";
        text += "public float3 any_shade<L : ITexLookup, C : ILightContext>(uint cls, uint block, SurfaceInput s, "
                "MaterialSample m, L tex, C light)\n{\n    switch (cls)\n    {\n";
        for (std::size_t i = 0; i < classes.size(); i++)
        {
            if (!classes[i].shaded) { continue; }
            text += "    case " + std::to_string(i) + ": return load_material<" + classes[i].name +
                    ">(block).shade(s, m, tex, light);\n";
        }
        text += "    default: return light.standard(m);\n    }\n}\n";

        return write_if_changed(path, text);
    }

    bool write_list(const std::vector<class_t>& classes, std::vector<std::string> overrides, const std::string& path)
    {
        std::sort(overrides.begin(), overrides.end());

        class_list_header_t header;
        header.class_count = static_cast<u32_t>(classes.size());
        header.override_count = static_cast<u32_t>(overrides.size());

        std::string bytes(reinterpret_cast<const char*>(&header), sizeof(header));
        for (const class_t& c : classes)
        {
            class_list_class_t entry;
            entry.guid = c.guid;
            entry.flags = c.shaded ? CLASS_LIST_SHADED : 0u;
            copy_into(entry.name, c.name);
            copy_into(entry.path, c.vfs_path);
            bytes.append(reinterpret_cast<const char*>(&entry), sizeof(entry));
        }
        for (const std::string& source : overrides)
        {
            class_list_override_t entry;
            copy_into(entry.path, source);
            bytes.append(reinterpret_cast<const char*>(&entry), sizeof(entry));
        }

        return write_if_changed(path, bytes);
    }
} // namespace tau::cooker::classes
