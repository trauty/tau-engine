#include "tau/particles/programs.h"

#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/particles/effect.h"
#include "tau/particles/pixels.h"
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

        struct child_t
        {
            asset_handle_t effect;
            // particle_child_t::id
            u32 id = 0;
            u32 version = 0;
            u32 library = 0;
            child_plan_t plan;
            std::string said;
        };

        std::vector<program_t> g_programs;
        u32 g_made = 0;
        std::vector<child_t> g_children;

        // what is new of them, into the log
        void say(std::string& said, const std::vector<issue_t>& issues, asset_handle_t asset,
                 const particle_effect_t& effect, std::string_view then)
        {
            std::string text;
            for (const issue_t& i : issues)
            {
                text += fmt::format("\n  {}: {}", place_of(effect, i.node, nodes::library()), i.text);
            }
            if (text == said) { return; }
            if (!text.empty()) { TAU_LOG_WARN("PARTICLES", "{}{}:{}", assets::path_of(asset), then, text); }
            said = std::move(text);
        }

        // the entry `last` is, or the one of them, or a new one
        template <typename T, typename F>
        u32 entry_of(std::vector<T>& list, u32 last, const F& is)
        {
            if (last < list.size() && is(list[last])) { return last; }
            u32 index = 0;
            while (index < list.size() && !is(list[index])) { index++; }
            return index;
        }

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
            p.next = {};
            say(p.said, c.issues, asset, effect, ", the emitter goes on as it was");
            if (!c.issues.empty()) { return; }
            if (c.plan.hash == p.plan.hash && c.plan.pixel == p.plan.pixel)
            {
                p.plan = std::move(c.plan);
                p.made = ++g_made;
                return;
            }
            p.next = std::move(c.plan);
            p.looked = 0;
        }
    } // namespace

    u32 update_program(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 emitter, u32 last)
    {
        const u32 id = effect.emitters[emitter].id;
        const u32 index =
            entry_of(g_programs, last, [&](const program_t& p) { return p.effect == asset.guid && p.emitter == id; });
        if (index == g_programs.size())
        {
            program_t& added = g_programs.emplace_back();
            added.effect = asset.guid;
            added.emitter = id;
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
        const bool draws = p.next.pixel == 0 || pixel_place(p.next.pixel) != NO_PLACE;
        if (p.next.hash != 0 && draws && p.looked != there)
        {
            p.looked = there;
            if (find_kernels(p.next.hash, p.update, p.look))
            {
                p.plan = std::exchange(p.next, {});
                p.made = ++g_made;
            }
        }
        return index;
    }

    bool has_kernels(u64 hash)
    {
        pipelines::pipeline_h update;
        pipelines::pipeline_h look;
        return find_kernels(hash, update, look);
    }

    const program_t& program(u32 index) { return g_programs[index]; }

    u32 update_child(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 child, u32 last)
    {
        const u32 id = effect.effects[child].id;
        const u32 index = entry_of(g_children, last, [&](const child_t& c) { return c.effect == asset && c.id == id; });
        if (index == g_children.size()) { g_children.push_back({.effect = asset, .id = id}); }
        child_t& c = g_children[index];
        const u32 library = nodes::library().version;
        if (c.version == version && c.library == library) { return index; }
        c.version = version;
        c.library = library;
        c.plan = compile_child(effect, child, nodes::library());
        say(c.said, c.plan.issues, asset, effect, "");
        return index;
    }

    const child_plan_t& child(u32 index) { return g_children[index].plan; }

    void report_child(u32 index, const particle_effect_t& effect, u32 child, std::string why)
    {
        child_t& c = g_children[index];
        say(c.said,
            {
                {effect.effects[child].id, std::move(why)}
        },
            c.effect, effect, ", left out");
    }

    void clear_programs()
    {
        g_programs.clear();
        g_children.clear();
    }
} // namespace tau::particles::detail
