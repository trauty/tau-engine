#include "picking.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/panels/hierarchy.h"
#include "tau/engine.h"
#include "tau/render/frame.h"
#include "tau/render/scene.h"
#include "tau/render/visbuffer.h"
#include "tau/rhi/readback.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <cstring>
#include <utility>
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
            u64 asked = 0;
            // what the slot was valid in
            const world_t* world = nullptr;
            u64 scene = 0;
        };

        struct request_t
        {
            renderer::graph::image_h ids;
            pick_t pick;
        };

        std::vector<pick_t> g_picks;
        bool g_click_requested = false;
        vec2 g_click_pixel;
        bool g_click_additive = false;
        bool g_hover_requested = false;
        vec2 g_hover_pixel;
        u64 g_hover_asked = 0;
        // answers to earlier requests are dropped
        u64 g_hover_from = 0;
        hover_t g_hover;

        void record_pick(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const request_t& r = *static_cast<const request_t*>(data);
            const VkRect2D rect = {
                {0,                  0},
                {TAU_VIS_PICK_WORDS, 1}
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
                renderer::visbuffer::pick(g, w, t, static_cast<u32>(pixel.x), static_cast<u32>(pixel.y),
                                          renderer::scene::clip_planes(*renderer::scene::of(world)));
            if (!ids.valid()) { return; }
            const request_t request = {
                .ids = ids,
                .pick = {.hover = hover,
                         .additive = additive,
                         .asked = g_hover_asked,
                         .world = &world,
                         .scene = renderer::scene::of(world)->generation},
            };
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "EditorPick", &record_pick, request, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, ids, renderer::graph::access_e::TRANSFER_SRC);
        }

        // in the main view, the frame of the request (made in Edit only); a pick the frame cannot answer (no
        // visibility buffer, outside the image) is dropped
        void build_pick(renderer::graph::graph_t& g, const renderer::frame::world_targets_t& w,
                        const renderer::frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!t.main) { return; }
            const bool click = std::exchange(g_click_requested, false);
            const bool hover = std::exchange(g_hover_requested, false);

            const world_t& world = engine::get_active_world();
            if (!renderer::scene::of(world)) { return; }
            if (click) { add_request(g, w, t, world, g_click_pixel, false, g_click_additive); }
            if (hover) { add_request(g, w, t, world, g_hover_pixel, true, false); }
        }
    } // namespace

    void init()
    {
        renderer::frame::register_producer("EditorPicking", renderer::FEATURE_ORDER_AFTER_POST, &build_pick);
        // the hover holds an entity id of the old world
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { clear_hover(); });
        events::on(events::event_e::WORLD_REPLACED, [](world_t&, editor_context_t&) { clear_hover(); });
    }

    void request_click(vec2 pixel, bool additive)
    {
        g_click_requested = true;
        g_click_pixel = pixel;
        g_click_additive = additive;
    }

    u64 request_hover(vec2 pixel)
    {
        g_hover_requested = true;
        g_hover_pixel = pixel;
        return ++g_hover_asked;
    }

    hover_t hover() { return g_hover; }

    void clear_hover()
    {
        g_hover = {};
        g_hover_from = g_hover_asked + 1;
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        for (auto it = g_picks.begin(); it != g_picks.end();)
        {
            std::vector<u8> bytes;
            if (!renderer::fetch_readback(it->ticket, bytes))
            {
                ++it;
                continue;
            }
            const pick_t pick = *it;
            it = g_picks.erase(it);

            // slots are reassigned by a load; a hot reload's world has other entities
            if (pick.world != &world || !renderer::scene::of(world) ||
                renderer::scene::of(world)->generation != pick.scene || bytes.size() < sizeof(u32) * TAU_VIS_PICK_WORDS)
            {
                continue;
            }

            struct answer_t
            {
                u32 slot;
                f32 position[3];
                f32 normal[3];
            } answer;
            static_assert(sizeof(answer) == sizeof(u32) * TAU_VIS_PICK_WORDS);
            std::memcpy(&answer, bytes.data(), sizeof(answer));
            const renderer::scene::owner_t owner = renderer::scene::instance_owner(world, answer.slot);
            const bool valid = world.registry.valid(owner.entity);

            if (pick.hover)
            {
                if (pick.asked < g_hover_from) { continue; }
                g_hover = {
                    .asked = pick.asked,
                    .valid = valid,
                    .entity = valid ? owner.entity : ecs::NULL_ENTITY,
                    .part = owner.part,
                    .position = {answer.position[0], answer.position[1], answer.position[2]},
                    .normal = {answer.normal[0],   answer.normal[1],   answer.normal[2]  }
                };
                continue;
            }

            const u64 guid = valid ? guid_system::ensure(world.registry, owner.entity) : 0;
            if (!pick.additive) { ctx.selection.set(guid); }
            else if (guid != 0) { ctx.selection.toggle(guid); }
            if (guid != 0) { panels::reveal_selection(); }
        }
    }
} // namespace tau::editor::picking
