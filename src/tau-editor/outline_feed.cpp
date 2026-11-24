#include "outline_feed.h"

#include "tau-editor/editor_context.h"
#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/render/outline.h"
#include "tau/render/scene.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <vector>

namespace tau::editor::outline_feed
{
    namespace
    {
        std::vector<u32_t> g_selected;
        std::vector<u32_t> g_highlighted;
        std::vector<ecs::entity_t> g_stack;

        // the renderer's slots; submesh ~0: all of them
        void add_slots(world_t& world, ecs::entity_t e, u32_t submesh, std::vector<u32_t>& out)
        {
            const mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(e);
            if (!mr) { return; }
            const renderer::scene::renderer_info_t info = renderer::scene::renderer_info(*world.render_scene, e);
            if (!info.found || info.first == renderer::table::NO_SLOT) { return; }
            const mesh_t* mesh = submesh == ~0u ? nullptr : assets::get(mr->mesh);
            for (u32_t i = 0; i < info.count; i++)
            {
                if (mesh && (i >= mesh->parts.size() || mesh->parts[i].submesh != submesh)) { continue; }
                out.push_back(info.first + i);
            }
        }
    } // namespace

    void submit(world_t& world, editor_context_t& ctx)
    {
        g_selected.clear();
        g_highlighted.clear();
        if (!world.render_scene) { return; }
        ecs::registry_t& reg = world.registry;

        for (const u64_t guid : ctx.selection.guids)
        {
            const ecs::entity_t root = guid_system::find(reg, guid);
            if (!reg.valid(root)) { continue; }
            g_stack.assign(1, root);
            while (!g_stack.empty())
            {
                const ecs::entity_t e = g_stack.back();
                g_stack.pop_back();
                add_slots(world, e, ~0u, g_selected);
                const transform_t* t = reg.try_get<transform_t>(e);
                for (ecs::entity_t c = t ? t->get_first_child() : ecs::NULL_ENTITY; c != ecs::NULL_ENTITY;
                     c = reg.get<transform_t>(c).get_next_sibling())
                {
                    g_stack.push_back(c);
                }
            }
        }

        const editor_context_t::slot_highlight_t& h = ctx.slot_highlight;
        if (h.guid != 0)
        {
            const ecs::entity_t e = guid_system::find(reg, h.guid);
            if (reg.valid(e)) { add_slots(world, e, h.all ? ~0u : h.submesh, g_highlighted); }
        }
        renderer::outline::submit(world, g_selected, g_highlighted);
    }
} // namespace tau::editor::outline_feed
