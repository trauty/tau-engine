#include "outline_feed.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/scene_view.h"
#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/components/renderer.h"
#include "tau/ecs.h"
#include "tau/render/outline.h"
#include "tau/render/scene.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <utility>
#include <vector>

namespace tau::editor::outline_feed
{
    namespace
    {
        struct highlight_t
        {
            u64 guid = 0;
            u32 submesh = 0;
            bool all = false;
        };

        highlight_t g_highlight;
        std::vector<u32> g_selected;
        std::vector<u32> g_highlighted;
        std::vector<ecs::entity_t> g_stack;

        // the renderer's slots; submesh ~0: all of them
        void add_slots(world_t& world, ecs::entity_t e, u32 submesh, std::vector<u32>& out)
        {
            const mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(e);
            if (!mr) { return; }
            const renderer::scene::renderer_info_t info =
                renderer::scene::renderer_info(*renderer::scene::of(world), e);
            if (!info.found || info.first == renderer::table::NO_SLOT) { return; }
            const mesh_t* mesh = submesh == ~0u ? nullptr : assets::get(mr->mesh);
            for (u32 i = 0; i < info.count; i++)
            {
                if (mesh && (i >= mesh->parts.size() || mesh->parts[i].submesh != submesh)) { continue; }
                out.push_back(info.first + i);
            }
        }
    } // namespace

    void highlight(u64 guid, u32 submesh, bool all) { g_highlight = {guid, submesh, all}; }

    void submit(world_t& world, const editor_context_t& ctx)
    {
        g_selected.clear();
        g_highlighted.clear();
        const highlight_t h = std::exchange(g_highlight, {});
        if (!renderer::scene::of(world)) { return; }
        ecs::registry_t& reg = world.registry;

        const bool outlined = scene_view::gizmo_level() != scene_view::gizmo_level_e::NONE;
        for (const u64 guid : outlined ? ctx.selection.keys() : std::span<const u64>{})
        {
            const ecs::entity_t root = guid_system::find(reg, guid);
            // its subtree is walked from the selected one above
            if (!reg.valid(root) || scene_edit::selected_above(world, ctx, root)) { continue; }
            g_stack.assign(1, root);
            while (!g_stack.empty())
            {
                const ecs::entity_t e = g_stack.back();
                g_stack.pop_back();
                add_slots(world, e, ~0u, g_selected);
                for (ecs::entity_t c = transform_system::first_child(reg, e); c != ecs::NULL_ENTITY;
                     c = transform_system::next_sibling(reg, c))
                {
                    g_stack.push_back(c);
                }
            }
        }

        if (h.guid != 0)
        {
            const ecs::entity_t e = guid_system::find(reg, h.guid);
            if (reg.valid(e)) { add_slots(world, e, h.all ? ~0u : h.submesh, g_highlighted); }
        }
        renderer::outline::submit(world, g_selected, g_highlighted);
    }
} // namespace tau::editor::outline_feed
