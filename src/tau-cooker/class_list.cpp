#include "class_list.h"

#include "tau/asset_sources.h"
#include "tau/assets/class_list_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/os.h"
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
#include <string_view>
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
            for (size_t i = 0; i + 1 < out.size(); i++)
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

        // the struct after [MaterialClass] or [ParticleClass] (false: none), and which it names among its interfaces
        bool class_in(const std::string& text, class_t& out)
        {
            static const std::regex pattern(
                R"(\[\s*(Material|Particle)Class\s*\][^;{]*?\bstruct\s+([A-Za-z_]\w*)\s*(?::([^{;]*))?)");
            static const std::regex shaded_pattern(R"(\bIShadedClass\b)");
            static const std::regex pixel_pattern(R"(\bIParticlePixel\b)");
            std::smatch match;
            const std::string code = strip_comments(text);
            if (!std::regex_search(code, match, pattern)) { return false; }
            const std::string bases = match[3].str();
            out.kind = match[1].str() == "Particle" ? class_kind_e::PARTICLE : class_kind_e::MATERIAL;
            out.name = match[2].str();
            out.shaded = out.kind == class_kind_e::MATERIAL && std::regex_search(bases, shaded_pattern);
            out.pixel = out.kind == class_kind_e::PARTICLE && std::regex_search(bases, pixel_pattern);
            return true;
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

                class_t c;
                if (!class_in(read_text(it->path()), c)) { continue; }

                c.source = it->path().generic_string();
                c.vfs_path = vfs::asset_path(ns, fs::relative(it->path(), dir, ec).generic_string());
                c.module = it->path().stem().string();
                c.guid = asset_sources::find_or_create_guid(c.source);
                found.push_back(std::move(c));
            }

            std::sort(found.begin(), found.end(),
                      [](const class_t& a, const class_t& b) { return a.vfs_path < b.vfs_path; });
            out.insert(out.end(), found.begin(), found.end());
        }

        write_e write_if_changed(const std::string& path, std::string_view bytes)
        {
            std::error_code ec;
            if (fs::exists(path, ec) && read_text(path) == bytes) { return write_e::SAME; }
            return os::write_file_atomic(path, bytes) ? write_e::WRITTEN : write_e::FAILED;
        }

        template <size_t N>
        void copy_into(char (&dst)[N], const std::string& src)
        { std::snprintf(dst, N, "%s", src.c_str()); }

        std::vector<const class_t*> of_kind(const std::vector<class_t>& classes, class_kind_e kind)
        {
            std::vector<const class_t*> out;
            for (const class_t& c : classes)
            {
                if (c.kind == kind) { out.push_back(&c); }
            }
            return out;
        }

        // a case per class returning its call, then the default
        std::string switch_over(const std::vector<const class_t*>& classes, bool class_t::* only, const char* load,
                                const std::string& call, const std::string& fallback)
        {
            std::string body = "    switch (cls)\n    {\n";
            for (size_t i = 0; i < classes.size(); i++)
            {
                if (only && !(classes[i]->*only)) { continue; }
                body += "    case " + std::to_string(i) + ": return " + load + "<" + classes[i]->name + ">(block)." +
                        call + ";\n";
            }
            return body + "    default: return " + fallback + ";\n    }\n";
        }

        std::string module_head(const std::vector<const class_t*>& classes, class_kind_e kind, const char* contract)
        {
            const bool material = kind == class_kind_e::MATERIAL;
            std::string text = std::string("// generated by the cooker from the ") +
                               (material ? "material" : "particle") + " class list\n";
            text += "module " + std::string(CLASS_MODULE_NAMES[static_cast<size_t>(kind)]) + ";\n\n__exported import " +
                    contract + ";\n";
            for (const class_t* c : classes) { text += "__exported import " + c->module + ";\n"; }
            return text;
        }

        std::string material_module(const std::vector<const class_t*>& classes)
        {
            std::string text = module_head(classes, class_kind_e::MATERIAL, "tau_material");
            text += "\npublic static const uint MATERIAL_CLASS_COUNT = " + std::to_string(classes.size()) + ";\n";
            u32 shaded = 0;
            for (size_t i = 0; i < classes.size(); i++) { shaded |= classes[i]->shaded ? 1u << i : 0u; }
            text += "// bit per class: an IShadedClass, lit by its own shade()\n";
            text += "public static const uint MATERIAL_CLASS_SHADED = " + std::to_string(shaded) + "u;\n";

            text += "\n// the material's class at `block`, bytes into the material heap\n";
            text +=
                "public MaterialSample any_surface<L : ITexLookup>(uint cls, uint block, SurfaceInput s, L tex)\n{\n" +
                switch_over(classes, nullptr, "load_material", "surface(s, tex)", "material_sample(s)") + "}\n";

            text +=
                "\npublic bool class_shaded(uint cls)\n{ return cls < 32u && ((MATERIAL_CLASS_SHADED >> cls) & 1u) != "
                "0u; }\n";
            text += "\n// a shaded class's shade(); any other class the engine's model\n";
            text += "public float3 any_shade<L : ITexLookup, C : ILightContext>(uint cls, uint block, SurfaceInput s, "
                    "MaterialSample m, L tex, C light)\n{\n" +
                    switch_over(classes, &class_t::shaded, "load_material", "shade(s, m, tex, light)",
                                "light.standard(m)") +
                    "}\n";
            return text;
        }

        std::string particle_module(const std::vector<const class_t*>& classes)
        {
            std::string text = module_head(classes, class_kind_e::PARTICLE, "tau_particle");
            text += "\n// a class's own pixel(), its parameters at `block`; any other class the engine's\n";
            text += "public ParticlePixel any_particle_pixel(uint cls, uint64_t block, ParticlePixelInput s)\n{\n" +
                    switch_over(classes, &class_t::pixel, "load_particle_class", "pixel(s)", "particle_pixel(s)") +
                    "}\n";
            return text;
        }
    } // namespace

    bool discover(const cook_env_t& env, std::vector<class_t>& out)
    {
        out.clear();
        for (const std::string& dir : env.include_dirs) { scan(dir, vfs::ENGINE_NS, out); }
        for (const std::string& dir : env.input_dirs) { scan(dir, env.name_space, out); }

        bool ok = true;
        const auto check_count = [&](class_kind_e kind, const char* what, u32 max)
        {
            const size_t count = of_kind(out, kind).size();
            if (count <= max) { return; }
            TAU_LOG_ERROR("CLASS_LIST", "{} {} classes, at most {}: merge some, variation goes through parameters",
                          count, what, max);
            ok = false;
        };
        check_count(class_kind_e::MATERIAL, "material", TAU_MATERIAL_CLASS_MAX);
        check_count(class_kind_e::PARTICLE, "particle", TAU_PARTICLE_CLASS_MAX);

        // their modules share one search path, a kernel names its class by the struct
        for (size_t i = 0; i < out.size(); i++)
        {
            for (size_t j = i + 1; j < out.size(); j++)
            {
                if (out[i].name == out[j].name || out[i].module == out[j].module)
                {
                    TAU_LOG_ERROR("CLASS_LIST", "{} and {} share a struct or file name: rename one", out[i].vfs_path,
                                  out[j].vfs_path);
                    ok = false;
                }
            }
        }

        for (size_t i = 0; i < out.size(); i++)
        {
            TAU_LOG_DEBUG("CLASS_LIST", "{} class {} ({}){}",
                          out[i].kind == class_kind_e::MATERIAL ? "material" : "particle", out[i].name, out[i].vfs_path,
                          out[i].shaded  ? ", shaded"
                          : out[i].pixel ? ", its own pixels"
                                         : "");
        }
        return ok;
    }

    write_e write_module(const std::vector<class_t>& classes, class_kind_e kind, const std::string& path)
    {
        const std::vector<const class_t*> own = of_kind(classes, kind);
        return write_if_changed(path, kind == class_kind_e::MATERIAL ? material_module(own) : particle_module(own));
    }

    write_e write_list(const std::vector<class_t>& classes, std::vector<u64> overrides, const std::string& path)
    {
        std::sort(overrides.begin(), overrides.end());

        class_list_header_t header;
        header.class_count = static_cast<u32>(classes.size());
        header.override_count = static_cast<u32>(overrides.size());

        byte_writer_t out;
        out.write(header);
        for (const class_t& c : classes)
        {
            class_list_class_t entry;
            entry.guid = c.guid;
            entry.flags = (c.shaded ? CLASS_LIST_SHADED : 0u) | (c.pixel ? CLASS_LIST_PIXEL : 0u);
            entry.kind = c.kind;
            copy_into(entry.name, c.name);
            copy_into(entry.path, c.vfs_path);
            out.write(entry);
        }
        for (const u64 guid : overrides) { out.write(class_list_override_t{guid}); }

        return write_if_changed(path, {reinterpret_cast<const char*>(out.data.data()), out.data.size()});
    }
} // namespace tau::cooker::classes
