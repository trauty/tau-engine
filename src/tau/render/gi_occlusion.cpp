#include "gi_occlusion.h"

#include "tau/profiling.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>

namespace tau::renderer::gi_occlusion
{
    namespace
    {
        constexpr const char* PATH = "engine://assets/shaders/gi_occlusion.slang";

        pipelines::pipeline_h g_search;
        pipelines::pipeline_h g_temporal;
        pipelines::pipeline_h g_filter;

        // what last frame left: the history of this view at this scale and size, written in frame `frame`
        struct history_state_t
        {
            u32_t view_hash = 0;
            u32_t scale = 0;
            VkExtent2D extent{};
            u64_t frame = ~0ull;
        };
        history_state_t g_hist;

        enum class step_e : u8_t
        {
            SEARCH,
            TEMPORAL,
            FILTER_X,
            FILTER_Y,
        };

        struct pass_t
        {
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h motion;
            graph::image_h raw;
            graph::image_h guide;
            // invalid: no history
            graph::image_h prev_guide;
            graph::image_h hist_in;
            graph::image_h hist_out;
            graph::image_h tmp;
            graph::image_h out;
            u32_t scale = 0;
            u32_t slices = 0;
            f32 n_max = 0.0f;
            u32_t view_hash = 0;
            step_e step = step_e::SEARCH;
        };

        // the ids of the images the step uses only
        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::GiOcclusionParams p = {.guide = graph::storage_id(g, d.guide), .scale = d.scale};
            pipelines::pipeline_h pipeline = g_filter;
            switch (d.step)
            {
            case step_e::SEARCH:
                pipeline = g_search;
                p.depth = graph::sampled_id(g, d.depth);
                p.normal = graph::storage_id(g, d.normal);
                p.raw = graph::storage_id(g, d.raw);
                p.slices = d.slices;
                break;
            case step_e::TEMPORAL:
                pipeline = g_temporal;
                p.raw = graph::storage_id(g, d.raw);
                p.hist_out = graph::storage_id(g, d.hist_out);
                if (d.hist_in.valid())
                {
                    p.depth = graph::sampled_id(g, d.depth);
                    p.motion = graph::storage_id(g, d.motion);
                    p.prev_guide = graph::storage_id(g, d.prev_guide);
                    p.hist_in = graph::storage_id(g, d.hist_in);
                    p.n_max = d.n_max;
                }
                break;
            case step_e::FILTER_X:
                p.hist_out = graph::storage_id(g, d.hist_out);
                p.tmp = graph::storage_id(g, d.tmp);
                p.axis = 0;
                break;
            case step_e::FILTER_Y:
                p.tmp = graph::storage_id(g, d.tmp);
                p.out = graph::storage_id(g, d.out);
                p.axis = 1;
                break;
            }
            if (!pipelines::bind(rc.cmd, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.guide);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_DO_GROUP - 1) / TAU_GI_DO_GROUP,
                          (extent.height + TAU_GI_DO_GROUP - 1) / TAU_GI_DO_GROUP, 1);
        }
    } // namespace

    void init()
    {
        g_search = pipelines::find(PATH, "cs_gi_occlusion");
        g_temporal = pipelines::find(PATH, "cs_gi_occlusion_temporal");
        g_filter = pipelines::find(PATH, "cs_gi_occlusion_filter");
    }

    void shutdown()
    {
        g_search = {};
        g_temporal = {};
        g_filter = {};
        g_hist = {};
    }

    void release(graph::graph_t& g)
    {
        if (g_hist.view_hash == 0) { return; }
        history::release_pair(g, g_hist.view_hash, "GiOcclusionHistory");
        history::release_pair(g, g_hist.view_hash, "GiOcclusionGuide");
        g_hist = {};
    }

    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view)
    {
        using graph::access_e;
        const gi_occlusion_e quality = settings::get().gi.occlusion;
        if (quality == gi_occlusion_e::OFF)
        {
            release(g);
            return;
        }
        ZoneScoped;

        const bool very_high = quality == gi_occlusion_e::VERY_HIGH;
        const u32_t scale = very_high ? 2u : 4u;
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const u32_t w = (extent.width + scale - 1) / scale;
        const u32_t h = (extent.height + scale - 1) / scale;
        const u64_t now = frame::frame_number();
        const bool valid = t.prev.valid && g_hist.frame + 1 == now && g_hist.view_hash == view.name_hash &&
                           g_hist.scale == scale && g_hist.extent.width == extent.width &&
                           g_hist.extent.height == extent.height;
        const auto image = [&](const char* name, VkFormat format)
        { return graph::create_image(g, name, {.format = format, .width = w, .height = h}); };

        const history::history_t hh = {t.prev.valid, t.prev.cut, t.prev.parity};
        const auto pair = [&](const char* current, const char* previous, VkFormat format)
        {
            return history::persistent_pair(
                g, view.name_hash, current, previous,
                {.format = format, .width = w, .height = h, .usage = VK_IMAGE_USAGE_STORAGE_BIT}, hh);
        };
        const history::pair_t hist = pair("GiOcclusionHistory", "PrevGiOcclusionHistory", VK_FORMAT_R16G16_SFLOAT);
        // last frame's texels' surfaces: one word each, not two full-res loads
        const history::pair_t guide = pair("GiOcclusionGuide", "PrevGiOcclusionGuide", VK_FORMAT_R32_UINT);
        pass_t d = {
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .motion = t.gbuffer.motion,
            .raw = image("GiOcclusionRaw", VK_FORMAT_R16_SFLOAT),
            .guide = guide.current,
            .prev_guide = valid ? guide.previous : graph::image_h{},
            .hist_in = valid ? hist.previous : graph::image_h{},
            .hist_out = hist.current,
            .tmp = image("GiOcclusionTmp", VK_FORMAT_R16G16_SFLOAT),
            .out = image("GiOcclusion", VK_FORMAT_R16_SFLOAT),
            .scale = scale,
            .slices = very_high ? 2u : 1u,
            // the history's seconds as frames at this frame rate
            .n_max = std::clamp(TAU_GI_DO_HISTORY_S / std::max(frame::history_dt(), 1e-4f), 1.0f, 64.0f),
            .view_hash = view.name_hash,
        };

        d.step = step_e::SEARCH;
        graph::pass_h pass = graph::add_pass(g, "GiOcclusion", &record, d);
        graph::use(g, pass, d.depth, access_e::SAMPLED);
        graph::use(g, pass, d.normal, access_e::STORAGE_READ);
        graph::use(g, pass, d.raw, access_e::STORAGE_WRITE);
        graph::use(g, pass, d.guide, access_e::STORAGE_WRITE);

        d.step = step_e::TEMPORAL;
        pass = graph::add_pass(g, "GiOcclusionTemporal", &record, d);
        graph::use(g, pass, d.raw, access_e::STORAGE_READ);
        graph::use(g, pass, d.guide, access_e::STORAGE_READ);
        graph::use(g, pass, d.hist_out, access_e::STORAGE_WRITE);
        if (d.hist_in.valid())
        {
            graph::use(g, pass, d.depth, access_e::SAMPLED);
            for (const graph::image_h im : {d.motion, d.prev_guide, d.hist_in})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
        }

        d.step = step_e::FILTER_X;
        pass = graph::add_pass(g, "GiOcclusionX", &record, d);
        graph::use(g, pass, d.hist_out, access_e::STORAGE_READ);
        graph::use(g, pass, d.guide, access_e::STORAGE_READ);
        graph::use(g, pass, d.tmp, access_e::STORAGE_WRITE);

        d.step = step_e::FILTER_Y;
        pass = graph::add_pass(g, "GiOcclusionY", &record, d);
        graph::use(g, pass, d.tmp, access_e::STORAGE_READ);
        graph::use(g, pass, d.guide, access_e::STORAGE_READ);
        graph::use(g, pass, d.out, access_e::STORAGE_WRITE);

        t.gi_screen.occlusion = d.out;
        t.gi_screen.occlusion_guide = d.guide;
        t.gi_screen.occlusion_scale = scale;
        g_hist = {view.name_hash, scale, extent, now};
    }
} // namespace tau::renderer::gi_occlusion
