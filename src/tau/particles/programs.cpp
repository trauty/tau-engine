#include "tau/particles/programs.h"

#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/particles/effect.h"
#include "tau/vfs.h"

#include <fmt/format.h>
#include <string>
#include <string_view>
#include <utility>

namespace tau::particles::detail
{
    namespace
    {
        namespace pipelines = renderer::pipelines;

        std::vector<program_t> g_programs;

        // both built: the project's own, or the engine's where a template is played as it is
        bool find_kernels(u64 hash, pipelines::pipeline_h& update, pipelines::pipeline_h& look)
        {
            for (const std::string_view ns : {vfs::GAME_NS, vfs::ENGINE_NS})
            {
                const std::string path = kernels_path(ns, hash);
                const pipelines::pipeline_h u = pipelines::lookup(path, KERNEL_UPDATE);
                const pipelines::pipeline_h l = pipelines::lookup(path, KERNEL_LOOK);
                if (pipelines::get(u) == VK_NULL_HANDLE || pipelines::get(l) == VK_NULL_HANDLE) { continue; }
                update = u;
                look = l;
                return true;
            }
            return false;
        }

        void make(program_t& p, asset_handle_t asset, const particle_effect_t& effect, u32 emitter)
        {
            compiled_t c = compile(effect, emitter, nodes::library());
            p.next_hash = 0;
            std::string issues;
            for (const issue_t& i : c.issues) { issues += fmt::format("\n  node {}: {}", i.node, i.text); }
            if (issues != p.said)
            {
                if (!issues.empty())
                {
                    TAU_LOG_WARN("PARTICLES", "{}, emitter {}, goes on as it was:{}", assets::path_of(asset),
                                 effect.emitters[emitter].name, issues);
                }
                p.said = std::move(issues);
            }
            if (!c.issues.empty()) { return; }
            if (c.hash == p.hash)
            {
                p.params = std::move(c.params);
                p.textures = std::move(c.textures);
                return;
            }
            p.next_hash = c.hash;
            p.looked = 0;
            p.next_params = std::move(c.params);
            p.next_textures = std::move(c.textures);
        }
    } // namespace

    u32 update_program(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 emitter, u32 last)
    {
        const u32 id = effect.emitters[emitter].id;
        const auto is = [&](const program_t& p) { return p.effect == asset.guid && p.emitter == id; };
        u32 index = last;
        if (index >= g_programs.size() || !is(g_programs[index]))
        {
            index = 0;
            while (index < g_programs.size() && !is(g_programs[index])) { index++; }
            if (index == g_programs.size()) { g_programs.push_back({.effect = asset.guid, .emitter = id}); }
        }

        program_t& p = g_programs[index];
        const u32 library = nodes::library().version;
        if (p.version != version || p.library != library)
        {
            p.version = version;
            p.library = library;
            make(p, asset, effect, emitter);
        }
        // 0: before the first kernel
        const u64 there = pipelines::version();
        if (p.next_hash != 0 && p.looked != there)
        {
            p.looked = there;
            if (find_kernels(p.next_hash, p.update, p.look))
            {
                p.hash = std::exchange(p.next_hash, 0);
                p.params = std::move(p.next_params);
                p.textures = std::move(p.next_textures);
            }
        }
        return index;
    }

    const program_t& program(u32 index) { return g_programs[index]; }

    void clear_programs() { g_programs.clear(); }
} // namespace tau::particles::detail
