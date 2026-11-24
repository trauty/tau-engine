#include "picking.h"

#include "tau-editor/editor_context.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/render/scene.h"
#include "tau/render/visbuffer.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <cstring>
#include <vector>

namespace tau::editor::picking
{
    namespace
    {
        struct pick_t
        {
            renderer::readback_ticket_t ticket = renderer::READBACK_NONE;
            bool additive = false;
            // what the slot was valid in
            const world_t* world = nullptr;
            u32_t loads = 0;
        };

        struct request_t
        {
            renderer::graph::image_h ids;
            VkOffset2D pixel{};
            pick_t pick;
        };

        editor_context_t* g_ctx = nullptr;
        std::vector<pick_t> g_picks;

        void record_pick(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const request_t& r = *static_cast<const request_t*>(data);
            const VkRect2D rect = {
                r.pixel, {1, 1}
            };
            pick_t pick = r.pick;
            pick.ticket =
                renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, r.ids),
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
            if (pick.ticket != renderer::READBACK_NONE) { g_picks.push_back(pick); }
        }

        // a click the frame cannot answer (no visibility buffer, outside the image) is dropped
        void build_pick(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!g_ctx || !g_ctx->click_pending) { return; }
            g_ctx->click_pending = false;

            const world_t& world = engine::get_active_world();
            if (g_ctx->cur_mode != editor_mode_e::EDIT || !world.render_scene) { return; }
            if (g_ctx->click_pos.x < 0.0f || g_ctx->click_pos.y < 0.0f) { return; }

            const renderer::graph::image_h ids = renderer::visbuffer::pick(g, t, static_cast<u32_t>(g_ctx->click_pos.x),
                                                                           static_cast<u32_t>(g_ctx->click_pos.y));
            if (!ids.valid()) { return; }

            const request_t request = {
                .ids = ids,
                .pixel = {0, 0},
                .pick = {.additive = g_ctx->click_additive, .world = &world, .loads = world.render_scene->loads},
            };
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "EditorPick", &record_pick, request, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, ids, renderer::graph::access_e::TRANSFER_SRC);
        }
    } // namespace

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        renderer::frame::register_producer("EditorPicking"_h, renderer::FEATURE_ORDER_AFTER_POST, &build_pick);
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        for (auto it = g_picks.begin(); it != g_picks.end();)
        {
            std::vector<u8_t> bytes;
            if (!renderer::fetch_readback(it->ticket, bytes))
            {
                ++it;
                continue;
            }
            const pick_t pick = *it;
            it = g_picks.erase(it);

            // slots are reassigned by a load; a hot reload's world has other entities
            if (ctx.cur_mode != editor_mode_e::EDIT || pick.world != &world || !world.render_scene ||
                world.render_scene->loads != pick.loads || bytes.size() < sizeof(u32_t))
            {
                continue;
            }

            u32_t slot = 0;
            std::memcpy(&slot, bytes.data(), sizeof(slot));
            const renderer::scene::owner_t owner = renderer::scene::instance_owner(world, slot);
            const u64_t guid =
                world.registry.valid(owner.entity) ? guid_system::ensure(world.registry, owner.entity) : 0;

            if (!pick.additive) { ctx.selection.set(guid); }
            else if (guid != 0) { ctx.selection.toggle(guid); }
            ctx.scroll_to_selection = guid != 0;
        }
    }
} // namespace tau::editor::picking
