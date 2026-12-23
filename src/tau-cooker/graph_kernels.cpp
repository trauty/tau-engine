#include "tau-cooker/graph_kernels.h"

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/nameof.h"
#include "tau/os.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/reflection.h"

#include "json/json.hpp"
#include <algorithm>
#include <exception>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string_view>
#include <utility>

namespace tau::cooker::graphs
{
    namespace
    {
        namespace fs = std::filesystem;
        namespace compile = particles::detail;

        std::string read_text(const fs::path& path)
        {
            std::ifstream file(path, std::ios::binary);
            return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        }

        // by path
        std::vector<fs::path> files_under(const std::string& dir, std::string_view extension)
        {
            std::vector<fs::path> out;
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) { return out; }
            for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
            {
                if (it->is_regular_file(ec) && it->path().extension() == extension) { out.push_back(it->path()); }
            }
            std::ranges::sort(out);
            return out;
        }

        // a reference decoded would load its asset
        void drop_refs(std::vector<scene_property_t>& fields)
        {
            std::erase_if(fields, [](const scene_property_t& p) { return p.type == scene_value_type_e::ASSET_REF; });
            for (scene_property_t& p : fields) { drop_refs(p.children); }
        }

        bool read_effect(const fs::path& path, const std::string& text, particle_effect_t& out)
        {
            const nlohmann::json source = nlohmann::json::parse(text, nullptr, false);
            const std::string_view type = type_key<particle_effect_t>();
            // cooking the asset itself logs what is wrong with it
            if (!source.is_object() || source.value("type", nlohmann::json{}) != type) { return false; }
            std::vector<scene_property_t> fields = data::parse_fields(source.value("fields", nlohmann::json::object()));
            drop_refs(fields);
            return data::decode(reflection::type_hash<particle_effect_t>(), &out, fields, path.generic_string());
        }

        std::string folder(const cook_env_t& env) { return env.generated_dir + "/particles"; }
        std::string kept_file(const cook_env_t& env) { return folder(env) + "/pixels.json"; }
        std::string pixel_source(const cook_env_t& env, u64 hash)
        { return folder(env) + "/" + compile::pixel_name(hash) + ".slang"; }

        bool write_source(const std::string& path, const std::string& text)
        {
            std::error_code ec;
            return (fs::exists(path, ec) && read_text(path) == text) || os::write_file_atomic(path, text);
        }

        void add(std::vector<code_t>& list, u64 hash, const std::string& source, owner_t owner)
        {
            const auto same = std::ranges::find(list, hash, &code_t::hash);
            code_t& code = same != list.end() ? *same : list.emplace_back(code_t{hash, source, {}});
            code.owners.push_back(std::move(owner));
        }

        std::vector<kept_t> read_kept(const cook_env_t& env)
        {
            std::vector<kept_t> out;
            const nlohmann::json json = nlohmann::json::parse(read_text(kept_file(env)), nullptr, false);
            if (!json.is_array()) { return out; }
            for (const nlohmann::json& one : json)
            {
                try
                {
                    out.push_back({one.at("effect").get<std::string>(), one.at("emitter").get<u32>(),
                                   assets::parse_guid(one.at("hash").get<std::string>()),
                                   one.at("lines").get<std::vector<u32>>()});
                }
                catch (const nlohmann::json::exception&)
                {
                    return {};
                }
            }
            return out;
        }

        // what an emitter had before `failed`, if anything, into the shader again
        void go_back(const cook_env_t& env, graphs_t& graphs, u32 effect, u32 emitter, u64 failed)
        {
            const std::string& path = graphs.effects[effect].vfs_path;
            const auto it = std::ranges::find_if(graphs.kept, [&](const kept_t& k)
                                                 { return k.emitter == emitter && k.effect == path; });
            std::error_code ec;
            if (it == graphs.kept.end() || it->hash == failed) { return; }
            const std::string source = pixel_source(env, it->hash);
            if (fs::exists(source, ec)) { add(graphs.pixels, it->hash, source, {effect, emitter, it->lines}); }
        }

        struct place_t
        {
            std::string file;
            u32 line = 0;
        };
        // one of Slang's errors, where it is first, then what its notes name
        struct error_t
        {
            std::string text;
            std::vector<place_t> places;
        };

        // error[E30015]: undefined identifier
        //  --> file.slang:8:21
        //   |
        // 8 | nothing(a);
        //   | ^^^^^^^ undefined identifier 'nothing'.
        std::vector<error_t> read_errors(const std::string& diagnostics)
        {
            static const std::regex head(R"(^(?:fatal )?(error|warning|note)(?:\[\w+\])?: (.+)$)");
            static const std::regex place(R"(^\s*--[->]\s(.+):(\d+):\d+\s*$)");
            static const std::regex mark(R"(^\s*\|\s*\^*\s*([^\s^].*)$)");

            std::vector<error_t> out;
            bool open = false;
            bool noted = false;
            std::istringstream text(diagnostics);
            for (std::string line; std::getline(text, line);)
            {
                std::smatch m;
                if (std::regex_match(line, m, head))
                {
                    noted = m[1] == "note";
                    if (!noted) { open = m[1] == "error"; }
                    if (m[1] == "error") { out.push_back({m[2], {}}); }
                }
                else if (!open) { continue; }
                else if (std::regex_match(line, m, place))
                {
                    out.back().places.push_back({m[1], static_cast<u32>(std::stoul(m[2]))});
                }
                else if (!noted && std::regex_match(line, m, mark)) { out.back().text = m[1]; }
            }
            // "compilation ceased"
            std::erase_if(out, [](const error_t& e) { return e.places.empty(); });
            return out;
        }

        std::vector<issue_t> read_issues(const graphs_t& graphs, const code_t& code, const std::string& diagnostics)
        {
            const fs::path own = fs::path(code.source).filename();
            std::vector<issue_t> out;
            for (const error_t& error : read_errors(diagnostics))
            {
                const auto at = std::ranges::find_if(error.places, [&own](const place_t& p)
                                                     { return fs::path(p.file).filename() == own; });
                if (at == error.places.end()) { continue; }
                std::string text = error.text;
                if (const place_t& first = error.places[0]; at != error.places.begin())
                {
                    text +=
                        " (" + fs::path(first.file).filename().string() + ", line " + std::to_string(first.line) + ")";
                }
                for (const owner_t& o : code.owners)
                {
                    const u32 node = at->line >= 1 && at->line <= o.lines.size() ? o.lines[at->line - 1] : 0;
                    issue_t issue = {graphs.effects[o.effect].vfs_path, node != 0 ? node : o.emitter, text};
                    if (std::ranges::find(out, issue) == out.end()) { out.push_back(std::move(issue)); }
                }
            }
            return out;
        }
    } // namespace

    std::vector<std::string> node_files(const cook_env_t& env)
    {
        std::vector<std::string> out;
        std::vector<std::string> dirs = env.include_dirs;
        dirs.insert(dirs.end(), env.input_dirs.begin(), env.input_dirs.end());
        for (const std::string& dir : dirs)
        {
            for (const fs::path& path : files_under(dir, ".slang"))
            {
                // one only in a comment costs a look at the file
                if (read_text(path).find("[ParticleNode(") != std::string::npos)
                {
                    out.push_back(path.generic_string());
                }
            }
        }
        return out;
    }

    bool generate(const cook_env_t& env, const nodes::library_t& library, const std::vector<fs::path>& named, bool full,
                  bool all, graphs_t& out)
    {
        out = {};
        if (!full) { out.kept = read_kept(env); }
        bool ok = true;

        const auto read_dir = [&](const std::string& dir, bool own)
        {
            for (const fs::path& path : files_under(dir, ".data"))
            {
                const std::string text = read_text(path);
                if (text.find(type_key<particle_effect_t>()) == std::string::npos) { continue; }
                particle_effect_t effect;
                try
                {
                    if (!read_effect(path, text, effect)) { continue; }
                }
                catch (const std::exception& e)
                {
                    TAU_LOG_ERROR("PARTICLES", "{}: {}", path.generic_string(), e.what());
                    continue;
                }

                const u32 index = static_cast<u32>(out.effects.size());
                const bool is_named = std::ranges::find(named, path) != named.end();
                const effect_t& added =
                    out.effects.emplace_back(effect_t{path, vfs_of(env, path), is_named, std::move(effect)});
                for (u32 i = 0; i < added.effect.emitters.size(); i++)
                {
                    const particle_emitter_t& emitter = added.effect.emitters[i];
                    if (!own && emitter.pixel.empty()) { continue; }
                    compile::compiled_t code = compile::compile(added.effect, i, library);
                    if (!code.issues.empty())
                    {
                        for (const compile::issue_t& issue : code.issues)
                        {
                            if (!all && !is_named) { break; }
                            // no failure of the cook: a graph saved half done is an everyday thing
                            TAU_LOG_WARN("PARTICLES", "{}, {}: {}", path.generic_string(),
                                         compile::place_of(added.effect, issue.node, library), issue.text);
                        }
                        go_back(env, out, index, emitter.id, 0);
                        continue;
                    }

                    if (own)
                    {
                        const std::string source = folder(env) + "/" + assets::guid_text(code.plan.hash) + ".slang";
                        ok = write_source(source, code.kernels.text) && ok;
                        add(out.kernels, code.plan.hash, source, {index, emitter.id, std::move(code.kernels.lines)});
                    }
                    if (code.plan.pixel != 0)
                    {
                        const std::string source = pixel_source(env, code.plan.pixel);
                        ok = write_source(source, code.pixel.text) && ok;
                        add(out.pixels, code.plan.pixel, source, {index, emitter.id, std::move(code.pixel.lines)});
                    }
                }
            }
        };
        for (const std::string& dir : env.include_dirs) { read_dir(dir, false); }
        for (const std::string& dir : env.input_dirs) { read_dir(dir, true); }
        return ok;
    }

    bool write_draw(const cook_env_t& env, graphs_t& graphs)
    {
        graphs.draw = 0;
        graphs.draw_source.clear();
        if (graphs.pixels.empty()) { return true; }

        std::ranges::sort(graphs.pixels, {}, &code_t::hash);
        std::string imports;
        std::string cases;
        for (size_t i = 0; i < graphs.pixels.size(); i++)
        {
            const std::string name = compile::pixel_name(graphs.pixels[i].hash);
            imports += "import " + name + ";\n";
            // the last for any other too: a case less, and only sprites with a program come here
            cases += i + 1 < graphs.pixels.size() ? "        case " + std::to_string(i) + "u: " : "        default: ";
            cases += "return particle_params<" + name + ">(at.emitter.pixel_params).pixel(s, at);\n";
        }
        // the namespace: each tree's shader is its own
        const std::string text =
            "// generated by the cooker from the particle effects of " + env.name_space +
            "\nimport tau_particle_draw;\n" + imports +
            "\nstruct Pixels : IParticlePixels\n{\n"
            "    static const bool OWN = true;\n"
            "    static ParticlePixel pixel(uint program, ParticlePixelInput s, ParticleOfPixel at)\n"
            "    {\n        switch (program)\n        {\n" +
            cases + "        }\n    }\n};\n\n#include \"tau_particle_entries.slangh\"\n";
        graphs.draw = std::max<u64>(hash_string64(text), 1);
        graphs.draw_source = folder(env) + "/draw_" + assets::guid_text(graphs.draw) + ".slang";
        return write_source(graphs.draw_source, text);
    }

    bool save_kept(const cook_env_t& env, const graphs_t& graphs)
    {
        nlohmann::json json = nlohmann::json::array();
        for (const code_t& code : graphs.pixels)
        {
            for (const owner_t& o : code.owners)
            {
                json.push_back({
                    {"effect",  graphs.effects[o.effect].vfs_path},
                    {"emitter", o.emitter                        },
                    {"hash",    assets::guid_text(code.hash)     },
                    {"lines",   o.lines                          },
                });
            }
        }
        std::error_code ec;
        if (json.empty() && !fs::exists(kept_file(env), ec)) { return true; }
        return write_source(kept_file(env), json.dump());
    }

    void sweep(const cook_env_t& env, const graphs_t& graphs)
    {
        const auto has = [](const std::vector<code_t>& list, const std::string& source)
        { return std::ranges::find(list, source, &code_t::source) != list.end(); };
        for (const fs::path& path : files_under(folder(env), ".slang"))
        {
            const std::string source = path.generic_string();
            if (has(graphs.kernels, source) || has(graphs.pixels, source) || source == graphs.draw_source) { continue; }
            std::error_code ec;
            fs::remove(path, ec);
        }
    }

    std::vector<issue_t> issues_of(const graphs_t& graphs, const code_t& code, const std::string& diagnostics)
    {
        std::vector<issue_t> out = read_issues(graphs, code, diagnostics);
        if (!out.empty()) { return out; }
        // found in the whole of it only
        const std::vector<error_t> errors = read_errors(diagnostics);
        const std::string text =
            "Its code does not compile" + (errors.empty() ? ", see the log" : ": " + errors[0].text);
        for (const owner_t& o : code.owners) { out.push_back({graphs.effects[o.effect].vfs_path, o.emitter, text}); }
        return out;
    }

    std::vector<issue_t> drop_failed(const cook_env_t& env, graphs_t& graphs, const std::string& diagnostics,
                                     std::span<const u64> cooked)
    {
        const std::vector<code_t> all = graphs.pixels;
        const bool placed =
            std::ranges::any_of(all, [&](const code_t& c) { return !read_issues(graphs, c, diagnostics).empty(); });
        std::vector<issue_t> out;
        for (const code_t& code : all)
        {
            // an error without a place: of what is new
            if (!placed && std::ranges::find(cooked, code.hash) != cooked.end()) { continue; }
            const std::vector<issue_t> issues =
                placed ? read_issues(graphs, code, diagnostics) : issues_of(graphs, code, diagnostics);
            if (issues.empty()) { continue; }
            out.insert(out.end(), issues.begin(), issues.end());
            std::erase_if(graphs.pixels, [&code](const code_t& c) { return c.hash == code.hash; });
            for (const owner_t& o : code.owners) { go_back(env, graphs, o.effect, o.emitter, code.hash); }
        }
        return out;
    }
} // namespace tau::cooker::graphs