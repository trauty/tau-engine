#include "tau/game.h"

#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau::game
{
    namespace
    {
        struct hook_t
        {
            hook_e when;
            hook_fn fn;
        };

        std::vector<hook_t>& hooks()
        {
            static std::vector<hook_t> list;
            return list;
        }

        struct scene_hook_t
        {
            scene_hook_e when;
            scene_hook_fn fn;
        };

        std::vector<scene_hook_t>& scene_hooks()
        {
            static std::vector<scene_hook_t> list;
            return list;
        }

        struct entry_t
        {
            system_fn fn = nullptr;
            const char* name = "";
            system_desc_t desc;
        };

        struct registry_t
        {
            std::vector<entry_t> entries;
            std::array<std::vector<system_t>, static_cast<size_t>(stage_e::COUNT)> sorted;
            // (kept, refused): one address under two names, logged at the next sort (registrars run before logging)
            std::vector<std::pair<std::string, std::string>> shared;
            bool dirty = false;
        };

        // static registrars run before main: a function-local static
        registry_t& registry()
        {
            static registry_t r;
            return r;
        }

        const entry_t* find(const registry_t& r, system_fn fn)
        {
            const auto it =
                std::find_if(r.entries.begin(), r.entries.end(), [fn](const entry_t& e) { return e.fn == fn; });
            return it != r.entries.end() ? &*it : nullptr;
        }

        // one stage: Kahn's algorithm, the lowest registration first among the ready ones
        void sort_stage(registry_t& r, stage_e stage)
        {
            std::vector<system_t>& out = r.sorted[static_cast<size_t>(stage)];
            out.clear();

            // entries stay in registration order
            std::vector<const entry_t*> nodes;
            for (const entry_t& e : r.entries)
            {
                if (e.desc.stage == stage) { nodes.push_back(&e); }
            }

            const size_t n = nodes.size();
            auto index_of = [&](system_fn fn) -> size_t
            {
                for (size_t i = 0; i < n; i++)
                {
                    if (nodes[i]->fn == fn) { return i; }
                }
                return n;
            };

            // edges[i]: nodes that wait for i
            std::vector<std::vector<size_t>> edges(n);
            std::vector<u32> waits(n, 0);
            auto link = [&](const entry_t& from, size_t i, system_fn other, bool after)
            {
                if (other == nullptr) { return; }
                const size_t j = index_of(other);
                if (j < n)
                {
                    const size_t first = after ? j : i;
                    const size_t second = after ? i : j;
                    edges[first].push_back(second);
                    waits[second]++;
                    return;
                }
                const entry_t* o = find(r, other);
                if (!o)
                {
                    TAU_LOG_WARN("GAME", "System {}: a system it runs {} is not registered", from.name,
                                 after ? "after" : "before");
                    return;
                }
                // another stage: the stage order decides, a contradiction can't be met
                const bool met = after ? o->desc.stage < stage : o->desc.stage > stage;
                if (!met)
                {
                    TAU_LOG_WARN("GAME", "System {} runs {} {}, which is in a {} stage", from.name,
                                 after ? "after" : "before", o->name, after ? "later" : "earlier");
                }
            };
            for (size_t i = 0; i < n; i++)
            {
                for (system_fn fn : nodes[i]->desc.after) { link(*nodes[i], i, fn, true); }
                for (system_fn fn : nodes[i]->desc.before) { link(*nodes[i], i, fn, false); }
            }

            std::vector<bool> placed(n, false);
            for (size_t round = 0; round < n; round++)
            {
                size_t pick = n;
                for (size_t i = 0; i < n; i++)
                {
                    if (!placed[i] && waits[i] == 0)
                    {
                        pick = i;
                        break;
                    }
                }
                if (pick == n) { break; }
                placed[pick] = true;
                out.push_back({nodes[pick]->fn, nodes[pick]->name});
                for (size_t j : edges[pick]) { waits[j]--; }
            }

            // a cycle: the rest in registration order
            if (out.size() < n)
            {
                std::string names;
                for (size_t i = 0; i < n; i++)
                {
                    if (placed[i]) { continue; }
                    names += names.empty() ? "" : ", ";
                    names += nodes[i]->name;
                    out.push_back({nodes[i]->fn, nodes[i]->name});
                }
                TAU_LOG_ERROR("GAME", "Systems order each other in a cycle, run in registration order: {}", names);
            }
        }
    } // namespace

    void add_system(system_fn fn, const char* name, const system_desc_t& desc)
    {
        registry_t& r = registry();
        if (fn == nullptr || desc.stage >= stage_e::COUNT) { return; }
        if (const entry_t* e = find(r, fn))
        {
            // the same function under another name, or identical code a linker folded: the second would never run
            if (name != nullptr && std::string_view(e->name) != name)
            {
                r.shared.emplace_back(e->name, name);
                r.dirty = true;
            }
            return;
        }

        r.entries.push_back({fn, name != nullptr ? name : "", desc});
        r.dirty = true;
    }

    void remove_system(system_fn fn)
    {
        registry_t& r = registry();
        if (std::erase_if(r.entries, [fn](const entry_t& e) { return e.fn == fn; }) > 0) { r.dirty = true; }
    }

    void add_hook(hook_e when, hook_fn fn)
    {
        if (fn != nullptr) { hooks().push_back({when, fn}); }
    }

    void run_hooks(hook_e when, tau::world_t& world)
    {
        for (const hook_t& hook : hooks())
        {
            if (hook.when == when) { hook.fn(world); }
        }
    }

    void add_scene_hook(scene_hook_e when, scene_hook_fn fn)
    {
        if (fn != nullptr) { scene_hooks().push_back({when, fn}); }
    }

    void run_scene_hooks(scene_hook_e when, tau::world_t& world, tau::scene_id_t scene)
    {
        for (const scene_hook_t& hook : scene_hooks())
        {
            if (hook.when == when) { hook.fn(world, scene); }
        }
    }

    std::span<const system_t> systems(stage_e stage)
    {
        registry_t& r = registry();
        if (r.dirty)
        {
            r.dirty = false;
            for (const auto& [kept, refused] : r.shared)
            {
                TAU_LOG_ERROR("GAME",
                              "Systems {} and {} share one address (one function, or identical code folded by the "
                              "linker): {} does not run",
                              kept, refused, refused);
            }
            r.shared.clear();
            for (size_t s = 0; s < static_cast<size_t>(stage_e::COUNT); s++) { sort_stage(r, static_cast<stage_e>(s)); }
        }
        return r.sorted[static_cast<size_t>(stage)];
    }

    namespace
    {
        u32 remove_hooks_of(void* module_base)
        {
            const auto of_module = [module_base](const auto& hook)
            { return os::module_base_of(reinterpret_cast<const void*>(hook.fn)) == module_base; };
            return static_cast<u32>(std::erase_if(hooks(), of_module) + std::erase_if(scene_hooks(), of_module));
        }

        u32 remove_systems_of(void* module_base)
        {
            registry_t& r = registry();
            const u32 removed = static_cast<u32>(
                std::erase_if(r.entries, [module_base](const entry_t& e)
                              { return os::module_base_of(reinterpret_cast<const void*>(e.fn)) == module_base; }));
            if (removed > 0) { r.dirty = true; }
            return removed;
        }

        bool g_quit = false;

        const modules::unload_hook_registrar_t g_unload({"hook(s)", &remove_hooks_of});
        const modules::unload_hook_registrar_t g_unload_systems({"system(s)", &remove_systems_of});
    } // namespace

    void quit() { g_quit = true; }

    namespace detail
    {
        bool take_quit() { return std::exchange(g_quit, false); }
    } // namespace detail
} // namespace tau::game
