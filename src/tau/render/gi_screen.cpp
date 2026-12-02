#include "gi_screen.h"

#include "tau/profiling.h"
#include "tau/render/gi.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/visbuffer.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tau::renderer::gi_screen
{
    namespace
    {
        constexpr const char* GATHER_PATH = "engine://assets/shaders/gi_gather.slang";
        constexpr const char* DENOISE_PATH = "engine://assets/shaders/gi_denoise.slang";

        pipelines::pipeline_h g_gather;
        pipelines::pipeline_h g_denoise;
        pipelines::pipeline_h g_view;

        // the young blur: the main view's matrix last frame, the frames it has left
        struct young_t
        {
            u32_t view_hash = 0;
            mat4 view = mat4::zero();
            u32_t left = 0;
        };
        young_t g_young;

        struct gather_pass_t
        {
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h albedo;
            graph::image_h motion;
            // invalid: no screen reuse
            graph::image_h prev_color;
            visbuffer::drawn_lod_t lod;
            frame::targets_t::gi_screen_t out;
            u32_t view_hash = 0;
            u32_t young = 0;
        };

        void record_gather(const graph::record_ctx_t& rc, const void* data)
        {
            const gather_pass_t& d = *static_cast<const gather_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiGatherParams p = {
                .clusters = visbuffer::drawn_lod_clusters(g, d.lod),
                .depth = graph::sampled_id(g, d.depth),
                .normal = graph::storage_id(g, d.normal),
                .albedo = graph::sampled_id(g, d.albedo),
                .motion = graph::storage_id(g, d.motion),
                .vis = visbuffer::drawn_lod_vis(g, d.lod),
                .prev_color = d.prev_color.valid() ? graph::sampled_id(g, d.prev_color) : 0u,
                .sh = graph::storage_id(g, d.out.sh),
                .l1 = graph::storage_id(g, d.out.l1),
                .aux = graph::storage_id(g, d.out.aux),
                .guide = graph::storage_id(g, d.out.guide),
                .scale = d.out.scale,
                .young = d.young,
            };
            if (!pipelines::bind(rc.cmd, g_gather, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out.sh);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP,
                          (extent.height + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP, 1);
        }

        struct denoise_pass_t
        {
            graph::image_h in_sh;
            graph::image_h in_l1;
            graph::image_h out_sh;
            graph::image_h out_l1;
            graph::image_h guide;
            graph::image_h aux;
            u32_t axis = 0;
            u32_t radius = 0;
            u32_t young_radius = 0;
            u32_t scale = 0;
            f32 z_near = 0.0f;
            u32_t view_hash = 0;
        };

        void record_denoise(const graph::record_ctx_t& rc, const void* data)
        {
            const denoise_pass_t& d = *static_cast<const denoise_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiDenoiseParams p = {
                .in_sh = graph::storage_id(g, d.in_sh),
                .in_l1 = graph::storage_id(g, d.in_l1),
                .out_sh = graph::storage_id(g, d.out_sh),
                .out_l1 = graph::storage_id(g, d.out_l1),
                .guide = graph::storage_id(g, d.guide),
                .aux = graph::storage_id(g, d.aux),
                .axis = d.axis,
                .radius = d.radius,
                .young_radius = d.young_radius,
                .scale = d.scale,
                .z_near = d.z_near,
            };
            if (!pipelines::bind(rc.cmd, g_denoise, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out_sh);
            const u32_t along = d.axis == 0 ? extent.width : extent.height;
            const u32_t across = d.axis == 0 ? extent.height : extent.width;
            vkCmdDispatch(rc.cmd, (along + TAU_GI_DENOISE_GROUP - 1) / TAU_GI_DENOISE_GROUP, across, 1);
        }

        struct view_pass_t
        {
            graph::image_h sh;
            graph::image_h l1;
            graph::image_h aux;
            graph::image_h color;
            graph::image_h normal;
            graph::image_h depth;
            u32_t scale = 0;
            u32_t view = 0;
            u32_t view_hash = 0;
        };

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& d = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiScreenViewParams p = {
                .sh = graph::storage_id(g, d.sh),
                .l1 = graph::storage_id(g, d.l1),
                .aux = graph::storage_id(g, d.aux),
                .scale = d.scale,
                .color = graph::storage_id(g, d.color),
                .normal = graph::storage_id(g, d.normal),
                .depth = graph::sampled_id(g, d.depth),
                .view = d.view,
            };
            if (!pipelines::bind(rc.cmd, g_view, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // within TAU_GI_YOUNG_FRAMES of the view's matrix changing (any move or turn)
        bool young(const frame::render_view_t& view)
        {
            if (g_young.view_hash != view.name_hash || std::memcmp(&g_young.view, &view.view, sizeof(mat4)) != 0)
            {
                g_young = {view.name_hash, view.view, TAU_GI_YOUNG_FRAMES};
            }
            else if (g_young.left > 0) { g_young.left--; }
            return g_young.left > 0;
        }
    } // namespace

    void init()
    {
        g_gather = pipelines::find(GATHER_PATH, "cs_gi_gather");
        g_denoise = pipelines::find(DENOISE_PATH, "cs_gi_denoise");
        g_view = pipelines::find(GATHER_PATH, "cs_gi_screen_view");
    }

    void shutdown()
    {
        g_gather = {};
        g_denoise = {};
        g_view = {};
        g_young = {};
    }

    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view, frame::debug_view_e debug_view)
    {
        using graph::access_e;
        t.gi_screen = {};
        if (!t.gi.cache.valid() || !t.gbuffer.normal.valid() || !t.vis.valid()) { return; }
        ZoneScoped;

        const gi_settings_t& s = settings::get().gi;
        const u32_t scale = std::clamp(s.gather_scale, 1u, 4u);
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const u32_t w = (extent.width + scale - 1) / scale;
        const u32_t h = (extent.height + scale - 1) / scale;
        const auto image = [&](const char* name, VkFormat format)
        { return graph::create_image(g, name, {.format = format, .width = w, .height = h}); };

        frame::targets_t::gi_screen_t& o = t.gi_screen;
        o.sh = image("GiGatherSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        o.l1 = image("GiGatherL1", VK_FORMAT_R16G16_SFLOAT);
        o.aux = image("GiGatherAux", VK_FORMAT_R32_UINT);
        o.guide = image("GiGatherGuide", VK_FORMAT_R32_UINT);
        o.scale = scale;
        o.lit_from_gather = debug_view == frame::debug_view_e::GI_GATHER;

        gather_pass_t gp = {
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .albedo = t.gbuffer.albedo,
            .motion = t.gbuffer.motion,
            // a cut, a resize or the first frame: nothing to reuse
            .prev_color = t.prev.valid ? t.prev.color : graph::image_h{},
            .lod = visbuffer::drawn_lod(t),
            .out = o,
            .view_hash = view.name_hash,
            .young = young(view) ? 1u : 0u,
        };
        graph::pass_h pass = graph::add_pass(g, "GiGather", &record_gather, gp);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, t.gbuffer.albedo, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.motion})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        if (gp.prev_color.valid()) { graph::use(g, pass, gp.prev_color, access_e::SAMPLED); }
        for (const graph::image_h im : {o.sh, o.l1, o.aux, o.guide})
        {
            graph::use(g, pass, im, access_e::STORAGE_WRITE);
        }
        visbuffer::use_drawn_lod(g, pass, t);
        // the cache, the probes and the far field; the hits' tables
        graph::use(g, pass, t.gi.cache, access_e::STORAGE_READ);
        gi::use(g, pass, t);
        sky::use(g, pass, t.sky);
        if (t.vis_tiles.materials.valid()) { graph::use(g, pass, t.vis_tiles.materials, access_e::STORAGE_READ); }

        // the denoise: along x into a temporary, along y into the denoised pair
        const graph::image_h tmp_sh = image("GiDenoiseTmpSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        const graph::image_h tmp_l1 = image("GiDenoiseTmpL1", VK_FORMAT_R16G16_SFLOAT);
        o.denoised_sh = image("GiDenoisedSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        o.denoised_l1 = image("GiDenoisedL1", VK_FORMAT_R16G16_SFLOAT);
        denoise_pass_t dp = {
            .guide = o.guide,
            .aux = o.aux,
            .radius = std::clamp(s.denoise_radius, 1u, TAU_GI_DENOISE_MAX_RADIUS),
            .young_radius = gp.young != 0 ? TAU_GI_YOUNG_RADIUS : 0u,
            .scale = scale,
            .z_near = std::fabs(view.projection[3][2]),
            .view_hash = view.name_hash,
        };
        for (u32_t axis = 0; axis < 2; axis++)
        {
            dp.axis = axis;
            dp.in_sh = axis == 0 ? o.sh : tmp_sh;
            dp.in_l1 = axis == 0 ? o.l1 : tmp_l1;
            dp.out_sh = axis == 0 ? tmp_sh : o.denoised_sh;
            dp.out_l1 = axis == 0 ? tmp_l1 : o.denoised_l1;
            pass = graph::add_pass(g, axis == 0 ? "GiDenoiseX" : "GiDenoiseY", &record_denoise, dp);
            for (const graph::image_h im : {dp.in_sh, dp.in_l1, o.guide, o.aux})
            {
                graph::use(g, pass, im, access_e::STORAGE_READ);
            }
            graph::use(g, pass, dp.out_sh, access_e::STORAGE_WRITE);
            graph::use(g, pass, dp.out_l1, access_e::STORAGE_WRITE);
        }
    }

    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
    {
        if (!t.gi_screen.lit_from_gather) { return; }
        graph::use(g, pass, t.gi_screen.sh, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.gi_screen.l1, graph::access_e::STORAGE_READ);
    }

    bool is_view(frame::debug_view_e view)
    {
        using e = frame::debug_view_e;
        return view == e::GI_ONLY || view == e::GI_GATHER || view == e::GI_GATHER_SOURCE;
    }

    bool is_raw_view(frame::debug_view_e view) { return view == frame::debug_view_e::GI_GATHER_SOURCE; }

    void view(graph::graph_t& g, frame::targets_t& t, u32_t view_hash, frame::debug_view_e view)
    {
        using graph::access_e;
        if (!is_view(view) || !t.scene_color.valid()) { return; }
        const frame::targets_t::gi_screen_t& o = t.gi_screen;
        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const graph::image_h color =
            graph::create_image(g, "GiScreenView",
                                {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                 .width = extent.width,
                                 .height = extent.height,
                                 .clear = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
                                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
        t.scene_color = color;
        // no gather this frame (GI off, nothing drawn): black
        if (!o.sh.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "GiScreenViewClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, color, access_e::COLOR_WRITE, graph::load_e::CLEAR);
            return;
        }
        const bool gathered = view == frame::debug_view_e::GI_GATHER;
        const view_pass_t data = {
            .sh = gathered ? o.sh : o.denoised_sh,
            .l1 = gathered ? o.l1 : o.denoised_l1,
            .aux = o.aux,
            .color = color,
            .normal = t.gbuffer.normal,
            .depth = t.scene_depth,
            .scale = o.scale,
            .view = static_cast<u32_t>(view),
            .view_hash = view_hash,
        };
        const graph::pass_h pass = graph::add_pass(g, "GiScreenView", &record_view, data);
        for (const graph::image_h im : {data.sh, data.l1, data.aux, data.normal})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, color, access_e::STORAGE_WRITE);
        sky::use(g, pass, t.sky);
    }
} // namespace tau::renderer::gi_screen
