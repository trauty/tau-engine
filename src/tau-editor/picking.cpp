#include "picking.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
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
            bool hover = false;
            bool additive = false;
            // what the slot was valid in
            const world_t* world = nullptr;
            u64_t scene = 0;
        };

        struct request_t
        {
            renderer::graph::image_h ids;
            pick_t pick;
        };

        editor_context_t* g_ctx = nullptr;
        std::vector<pick_t> g_picks;
        bool g_hover_requested = false;
        vec2 g_hover_pixel;
        hover_t g_hover;

        void record_pick(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const request_t& r = *static_cast<const request_t*>(data);
            const VkRect2D rect = {
                {0, 0},
                {1, 1}
            };
            pick_t pick = r.pick;
            pick.ticket = renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, r.ids),
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
            if (pick.ticket != renderer::READBACK_NONE) { g_picks.push_back(pick); }
        }

        void add_request(renderer::graph::graph_t& g, const renderer::frame::world_targets_t& w,
                         const renderer::frame::view_targets_t& t, const world_t& world, vec2 pixel, bool hover,
                         bool additive)
        {
            if (pixel.x < 0.0f || pixel.y < 0.0f) { return; }
            const renderer::graph::image_h ids =
                renderer::visbuffer::pick(g, w, t, static_cast<u32_t>(pixel.x), static_cast<u32_t>(pixel.y));
            if (!ids.valid()) { return; }
            const request_t request = {
                .ids = ids,
                .pick = {.hover = hover,
                         .additive = additive,
                         .world = &world,
                         .scene = world.render_scene->generation},
            };
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "EditorPick", &record_pick, request, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, ids, renderer::graph::access_e::TRANSFER_SRC);
        }

        // in the main view; a pick the frame cannot answer (no visibility buffer, outside the image) is dropped
        void build_pick(renderer::graph::graph_t& g, const renderer::frame::world_targets_t& w,
                        const renderer::frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!g_ctx || !t.main) { return; }
            const bool click = g_ctx->click_pending;
            const bool hover = g_hover_requested;
            g_ctx->click_pending = false;
            g_hover_requested = false;

            const world_t& world = engine::get_active_world();
            if (g_ctx->cur_mode != editor_mode_e::EDIT || !world.render_scene) { return; }
            if (click) { add_request(g, w, t, world, g_ctx->click_pos, false, g_ctx->click_additive); }
            if (hover) { add_request(g, w, t, world, g_hover_pixel, true, false); }
        }
    } // namespace

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        renderer::frame::register_producer("EditorPicking"_h, renderer::FEATURE_ORDER_AFTER_POST, &build_pick);
        // the hover holds an entity id of the old world
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { clear_hover(); });
        events::on(events::event_e::WORLD_REPLACED, [](world_t&, editor_context_t&) { clear_hover(); });
    }

    void request_hover(vec2 pixel)
    {
        g_hover_requested = true;
        g_hover_pixel = pixel;
    }

    hover_t hover() { return g_hover; }

    void clear_hover() { g_hover = {}; }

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
                world.render_scene->generation != pick.scene || bytes.size() < sizeof(u32_t))
            {
                continue;
            }

            u32_t slot = 0;
            std::memcpy(&slot, bytes.data(), sizeof(slot));
            const renderer::scene::owner_t owner = renderer::scene::instance_owner(world, slot);
            const bool valid = world.registry.valid(owner.entity);

            if (pick.hover)
            {
                g_hover = {valid, valid ? owner.entity : ecs::NULL_ENTITY, owner.part};
                continue;
            }

            const u64_t guid = valid ? guid_system::ensure(world.registry, owner.entity) : 0;
            if (!pick.additive) { ctx.selection.set(guid); }
            else if (guid != 0) { ctx.selection.toggle(guid); }
            ctx.scroll_to_selection = guid != 0;
        }
    }
} // namespace tau::editor::picking
