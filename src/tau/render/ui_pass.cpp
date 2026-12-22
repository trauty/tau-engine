#include "tau/render/ui_pass.h"

#include "tau/render/frame.h"
#include "tau/render/ui_shared.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/ui/draw_list.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace tau::renderer::ui_pass
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/ui.slang";

        struct draw_t
        {
            u32 view_hash;
            i32 layer;
            u32 first_quad;
            u32 quad_count;
            u32 first_state;
        };

        struct submitted_t
        {
            std::vector<gpu::UiQuad> quads;
            std::vector<gpu::UiState> states;
            std::vector<draw_t> draws;

            void clear()
            {
                quads.clear();
                states.clear();
                draws.clear();
            }
        };

        submitted_t g_submitted;
        submitted_t g_frame;
        VkDeviceAddress g_quads = 0;
        VkDeviceAddress g_states = 0;
        pipelines::pipeline_h g_pipeline;

        struct pass_t
        {
            u32 view_hash;
            // the target's, width | height << 16
            u32 size;
        };

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& pass = *static_cast<const pass_t*>(data);
            if (!pipelines::bind(rc, g_pipeline, frame::view_globals_offset(0))) { return; }
            const u32 flags = ctx.surface_gamma_format != VK_FORMAT_UNDEFINED ? TAU_UI_GAMMA_TARGET : 0u;
            for (const draw_t& d : g_frame.draws)
            {
                if (d.view_hash != pass.view_hash) { continue; }
                pipelines::push(rc.cmd, {g_quads + u64(d.first_quad) * sizeof(gpu::UiQuad),
                                         g_states + u64(d.first_state) * sizeof(gpu::UiState), flags, pass.size});
                vkCmdDraw(rc.cmd, d.quad_count * 6, 1, 0, 0);
            }
        }

        void add(graph::graph_t& g, u32 view_hash, VkExtent2D extent, graph::image_h target)
        {
            if (!target.valid() ||
                std::ranges::find(g_frame.draws, view_hash, &draw_t::view_hash) == g_frame.draws.end())
            {
                return;
            }
            if (g_quads == 0)
            {
                g_quads = upload_frame_data(g_frame.quads.data(), g_frame.quads.size() * sizeof(gpu::UiQuad));
                g_states = upload_frame_data(g_frame.states.data(), g_frame.states.size() * sizeof(gpu::UiState));
            }
            const graph::pass_h pass = graph::add_pass(
                g, "UI", &record, pass_t{view_hash, extent.width | extent.height << 16}, graph::PASS_ALIAS_VIEWS);
            graph::use(g, pass, target, graph::access_e::COLOR_READ_WRITE);
        }

        void build(graph::graph_t& g, const frame::world_targets_t&, const frame::view_targets_t& t, ecs::registry_t&)
        {
            if (frame::view_ui(t.view.name_hash)) { add(g, t.view.name_hash, t.view.output_extent, t.final_output); }
        }
    } // namespace

    void init()
    {
        g_pipeline = pipelines::find(SHADER_PATH, "fs_ui");
        frame::register_producer("UI", FEATURE_ORDER_UI, &build);
    }

    void shutdown()
    {
        g_pipeline = {};
        g_submitted.clear();
        g_frame.clear();
    }

    void begin_frame()
    {
        std::swap(g_submitted, g_frame);
        g_submitted.clear();
        g_quads = g_states = 0;
    }

    void build_canvas(graph::graph_t& g, u32 target_hash, VkExtent2D extent, graph::image_h image)
    {
        const graph::scope_t scope(g, "UI");
        add(g, target_hash, extent, image);
    }
} // namespace tau::renderer::ui_pass

namespace tau::ui
{
    void draw(const draw_list_t& list, i32 layer, u32 view_hash)
    {
        using namespace renderer::ui_pass;
        if (list.quads.empty()) { return; }
        submitted_t& s = g_submitted;
        const draw_t added = {
            .view_hash = view_hash,
            .layer = layer,
            .first_quad = static_cast<u32>(s.quads.size()),
            .quad_count = static_cast<u32>(list.quads.size()),
            .first_state = static_cast<u32>(s.states.size()),
        };
        s.draws.insert(std::ranges::upper_bound(s.draws, layer, {}, &draw_t::layer), added);
        s.quads.insert(s.quads.end(), list.quads.begin(), list.quads.end());
        for (const state_t& state : list.states)
        {
            s.states.push_back({
                .clip = {state.clip.min.x, state.clip.min.y, state.clip.max.x, state.clip.max.y},
                .axis_x = state.axis_x,
                .axis_y = state.axis_y,
                .offset = state.offset,
                .opacity = state.opacity,
                ._pad = 0.0f,
            });
        }
    }
} // namespace tau::ui
