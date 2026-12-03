#include "gi_screen.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/gi.h"
#include "tau/render/gi_occlusion.h"
#include "tau/render/history.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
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
        constexpr const char* UPSCALE_PATH = "engine://assets/shaders/gi_upscale.slang";

        pipelines::pipeline_h g_gather;
        pipelines::pipeline_h g_denoise;
        pipelines::pipeline_h g_upscale;
        pipelines::pipeline_h g_fixup;
        pipelines::pipeline_h g_view;

        // what last frame left for the main view's histories: the chain whole (gather history, denoise, upscale) in
        // frame `frame` at this scale and size, its pick, the full-res history's frame-count cap
        struct history_state_t
        {
            u32_t view_hash = 0;
            u32_t scale = 0;
            VkExtent2D extent{};
            u64_t frame = ~0ull;
            u32_t noise_frame = 0;
            f32 n_cap = 1.0f;
        };
        history_state_t g_hist;
        f32 g_n_max = 0.0f;
        // the view whose persistents are allocated (the gather view keeps some without the whole chain)
        u32_t g_alloc_view = 0;

        // a single persistent image per view, apart from the history pairs' keys (bit 1 set there)
        u32_t view_key(u32_t view_hash, const char* name)
        { return ((hash_string(name) ^ view_hash * 0x9E3779B1u) & ~3u) | 1u; }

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
            // invalid: no history
            graph::image_h prev_sh;
            graph::image_h prev_l1;
            graph::image_h prev_guide;
            graph::image_h prev_gi;
            u32_t prev_noise_frame = 0;
            f32 n_max = 0.0f;
            f32 n_dyn = 0.0f;
            u32_t view_hash = 0;
            u32_t young = 0;
        };

        u32_t storage_or_none(const graph::graph_t& g, graph::image_h im)
        { return im.valid() ? graph::storage_id(g, im) : 0u; }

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
                .prev_sh = storage_or_none(g, d.prev_sh),
                .prev_l1 = storage_or_none(g, d.prev_l1),
                .prev_guide = storage_or_none(g, d.prev_guide),
                .prev_gi = storage_or_none(g, d.prev_gi),
                .prev_noise_frame = d.prev_noise_frame,
                .n_max = d.n_max,
                .n_dyn = d.n_dyn,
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

        struct upscale_pass_t
        {
            graph::image_h sh;
            graph::image_h l1;
            graph::image_h guide;
            graph::image_h aux;
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h material;
            graph::image_h motion;
            graph::image_h prev_depth;
            graph::image_h prev_normal;
            // invalid: no history
            graph::image_h gi_in;
            graph::image_h side_in;
            graph::image_h gi_out;
            graph::image_h side_out;
            graph::buffer_h fixup;
            u32_t scale = 0;
            f32 n_max = 0.0f;
            f32 n_dyn = 0.0f;
            u32_t view_hash = 0;
        };

        gpu::GiUpscaleParams upscale_params(const graph::graph_t& g, const upscale_pass_t& d)
        {
            const bool history = d.gi_in.valid();
            return {
                .fixup = graph::address(g, d.fixup),
                .sh = graph::storage_id(g, d.sh),
                .l1 = graph::storage_id(g, d.l1),
                .guide = graph::storage_id(g, d.guide),
                .aux = graph::storage_id(g, d.aux),
                .depth = graph::sampled_id(g, d.depth),
                .normal = graph::storage_id(g, d.normal),
                .material = graph::storage_id(g, d.material),
                .motion = graph::storage_id(g, d.motion),
                .prev_depth = history ? graph::sampled_id(g, d.prev_depth) : 0u,
                .prev_normal = history ? graph::storage_id(g, d.prev_normal) : 0u,
                .gi_in = storage_or_none(g, d.gi_in),
                .gi_out = graph::storage_id(g, d.gi_out),
                .side_in = storage_or_none(g, d.side_in),
                .side_out = graph::storage_id(g, d.side_out),
                .scale = d.scale,
                .n_max = d.n_max,
                .n_dyn = d.n_dyn,
            };
        }

        // the fixup's list: no pixels, no groups (the first listed pixel sets the args' y and z)
        void record_fixup_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const VkBuffer b = graph::buffer(*rc.graph, *static_cast<const graph::buffer_h*>(data));
            vkCmdFillBuffer(rc.cmd, b, 0, TAU_GI_FIXUP_HEADER * 4, 0u);
        }

        void record_upscale(const graph::record_ctx_t& rc, const void* data)
        {
            const upscale_pass_t& d = *static_cast<const upscale_pass_t*>(data);
            const gpu::GiUpscaleParams p = upscale_params(*rc.graph, d);
            if (!pipelines::bind(rc.cmd, g_upscale, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(*rc.graph, d.gi_out);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_UPSCALE_GROUP - 1) / TAU_GI_UPSCALE_GROUP,
                          (extent.height + TAU_GI_UPSCALE_GROUP - 1) / TAU_GI_UPSCALE_GROUP, 1);
        }

        void record_fixup(const graph::record_ctx_t& rc, const void* data)
        {
            const upscale_pass_t& d = *static_cast<const upscale_pass_t*>(data);
            const gpu::GiUpscaleParams p = upscale_params(*rc.graph, d);
            if (!pipelines::bind(rc.cmd, g_fixup, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatchIndirect(rc.cmd, graph::buffer(*rc.graph, d.fixup), 0);
        }

        struct view_pass_t
        {
            graph::image_h sh;
            graph::image_h l1;
            graph::image_h aux;
            graph::image_h color;
            graph::image_h normal;
            graph::image_h depth;
            graph::image_h gi;
            graph::image_h occlusion;
            graph::image_h occlusion_guide;
            u32_t occlusion_scale = 0;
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
                .gi = storage_or_none(g, d.gi),
                .occlusion = storage_or_none(g, d.occlusion),
                .occlusion_guide = storage_or_none(g, d.occlusion_guide),
                .occlusion_scale = d.occlusion_scale,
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

        void use_occlusion(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
        {
            if (!t.gi_screen.occlusion.valid()) { return; }
            graph::use(g, pass, t.gi_screen.occlusion, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.gi_screen.occlusion_guide, graph::access_e::STORAGE_READ);
        }
    } // namespace

    void init()
    {
        g_gather = pipelines::find(GATHER_PATH, "cs_gi_gather");
        g_denoise = pipelines::find(DENOISE_PATH, "cs_gi_denoise");
        g_upscale = pipelines::find(UPSCALE_PATH, "cs_gi_upscale");
        g_fixup = pipelines::find(UPSCALE_PATH, "cs_gi_upscale_fixup");
        g_view = pipelines::find(GATHER_PATH, "cs_gi_screen_view");
    }

    void shutdown()
    {
        g_gather = {};
        g_denoise = {};
        g_upscale = {};
        g_fixup = {};
        g_view = {};
        g_young = {};
        g_hist = {};
        g_alloc_view = 0;
        g_n_max = 0.0f;
    }

    f32 history_n_max() { return g_n_max; }

    void release(graph::graph_t& g)
    {
        gi_occlusion::release(g);
        const u32_t vh = g_alloc_view;
        if (vh == 0) { return; }
        for (const char* name : {"GiScreen", "GiScreenSide", "GiGatherGuide"}) { history::release_pair(g, vh, name); }
        for (const char* name : {"GiDenoisedSH", "GiDenoisedL1"})
        {
            if (graph::persistent_alive(g, name, view_key(vh, name)))
            {
                graph::release_persistent(g, name, view_key(vh, name));
            }
        }
        g_alloc_view = 0;
        g_hist = {};
        g_young = {};
    }

    void build(graph::graph_t& g, frame::targets_t& t, const frame::render_view_t& view, frame::debug_view_e debug_view)
    {
        using graph::access_e;
        t.gi_screen = {};
        if (!t.gi.cache.valid() || !t.gbuffer.normal.valid() || !t.vis.valid()) { return; }
        ZoneScoped;

        const gi_settings_t& s = settings::get().gi;
        const u32_t scale = s.level == gi_level_e::REDUCED ? 4u : std::clamp(s.gather_scale, 1u, 4u);
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const u32_t w = (extent.width + scale - 1) / scale;
        const u32_t h = (extent.height + scale - 1) / scale;
        const auto image = [&](const char* name, VkFormat format)
        { return graph::create_image(g, name, {.format = format, .width = w, .height = h}); };
        const auto storage = [](VkFormat format, u32_t width, u32_t height) -> graph::image_desc_t
        { return {.format = format, .width = width, .height = height, .usage = VK_IMAGE_USAGE_STORAGE_BIT}; };

        frame::targets_t::gi_screen_t& o = t.gi_screen;
        o.scale = scale;
        // its view: the raw gather, no history (the chain starts over after it)
        o.lit_from_gather = debug_view == frame::debug_view_e::GI_GATHER;
        const gpu::GlobalData* globals = frame::find_view_globals(view.name_hash);
        const u32_t noise_frame = globals ? globals->noise_frame : 0u;
        const u64_t now = frame::frame_number();
        const bool valid = !o.lit_from_gather && t.prev.valid && g_hist.frame + 1 == now &&
                           g_hist.view_hash == view.name_hash && g_hist.scale == scale &&
                           g_hist.extent.width == extent.width && g_hist.extent.height == extent.height;
        // the full-res history's cap: 1 as it starts over, 8 after a directional light or sky edit, one more per frame
        if (!valid) { g_hist.n_cap = 1.0f; }
        else
        {
            if (t.gi.light_edit) { g_hist.n_cap = 8.0f; }
            g_hist.n_cap = std::min(g_hist.n_cap + 1.0f, 1e4f);
        }
        // the histories' seconds as frames at this frame rate
        const f32 dt = frame::history_dt();
        const f32 n_max = std::min(std::clamp(TAU_GI_HISTORY_S / dt, 8.0f, 256.0f), g_hist.n_cap);
        g_n_max = n_max;
        const f32 n_dyn = std::min(std::max(TAU_GI_HISTORY_DYN_S / dt, 4.0f), n_max);
        const f32 gather_max = std::clamp(TAU_GI_GATHER_HISTORY_S / dt, 2.0f, 64.0f);
        const f32 gather_dyn = std::min(std::max(TAU_GI_HISTORY_DYN_S / dt, 2.0f), gather_max);

        const history::history_t hh = {t.prev.valid, t.prev.cut, t.prev.parity};
        const history::pair_t guide = history::persistent_pair(g, view.name_hash, "GiGatherGuide", "PrevGiGatherGuide",
                                                               storage(VK_FORMAT_R32_UINT, w, h), hh);
        o.sh = image("GiGatherSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        o.l1 = image("GiGatherL1", VK_FORMAT_R16G16_SFLOAT);
        o.aux = image("GiGatherAux", VK_FORMAT_R32_UINT);
        o.guide = guide.current;
        // last frame's denoise output is this frame's gather history (read before the denoise rewrites it)
        o.denoised_sh = graph::persistent_image(g, "GiDenoisedSH", storage(VK_FORMAT_R16G16B16A16_SFLOAT, w, h),
                                                view_key(view.name_hash, "GiDenoisedSH"));
        o.denoised_l1 = graph::persistent_image(g, "GiDenoisedL1", storage(VK_FORMAT_R16G16_SFLOAT, w, h),
                                                view_key(view.name_hash, "GiDenoisedL1"));
        g_alloc_view = view.name_hash;
        history::pair_t gi;
        history::pair_t side;
        if (!o.lit_from_gather)
        {
            gi = history::persistent_pair(g, view.name_hash, "GiScreen", "PrevGiScreen",
                                          storage(VK_FORMAT_R16G16B16A16_SFLOAT, extent.width, extent.height), hh);
            side = history::persistent_pair(g, view.name_hash, "GiScreenSide", "PrevGiScreenSide",
                                            storage(VK_FORMAT_R32_UINT, extent.width, extent.height), hh);
            o.gi = gi.current;
            o.side = side.current;
        }

        gather_pass_t gp = {
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .albedo = t.gbuffer.albedo,
            .motion = t.gbuffer.motion,
            // a cut, a resize or the first frame: nothing to reuse
            .prev_color = t.prev.valid ? t.prev.color : graph::image_h{},
            .lod = visbuffer::drawn_lod(t),
            .out = o,
            .prev_sh = valid ? o.denoised_sh : graph::image_h{},
            .prev_l1 = valid ? o.denoised_l1 : graph::image_h{},
            .prev_guide = valid ? guide.previous : graph::image_h{},
            .prev_gi = valid ? gi.previous : graph::image_h{},
            .prev_noise_frame = g_hist.noise_frame,
            .n_max = gather_max,
            .n_dyn = gather_dyn,
            .view_hash = view.name_hash,
            .young = young(view) ? 1u : 0u,
        };
        g_hist.noise_frame = noise_frame;
        graph::pass_h pass = graph::add_pass(g, "GiGather", &record_gather, gp);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        // the rays through the fog
        volumetrics::use(g, pass, t);
        graph::use(g, pass, t.gbuffer.albedo, access_e::SAMPLED);
        for (const graph::image_h im : {t.gbuffer.normal, t.gbuffer.motion})
        {
            graph::use(g, pass, im, access_e::STORAGE_READ);
        }
        if (gp.prev_color.valid()) { graph::use(g, pass, gp.prev_color, access_e::SAMPLED); }
        for (const graph::image_h im : {gp.prev_sh, gp.prev_l1, gp.prev_guide, gp.prev_gi})
        {
            if (im.valid()) { graph::use(g, pass, im, access_e::STORAGE_READ); }
        }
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
        if (o.lit_from_gather) { return; }

        // the upscale + temporal into the full-res GI, then the pixels no tap matched
        const upscale_pass_t up = {
            .sh = o.denoised_sh,
            .l1 = o.denoised_l1,
            .guide = o.guide,
            .aux = o.aux,
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .material = t.gbuffer.material,
            .motion = t.gbuffer.motion,
            .prev_depth = t.prev.depth,
            .prev_normal = t.prev.normal,
            .gi_in = valid ? gi.previous : graph::image_h{},
            .side_in = valid ? side.previous : graph::image_h{},
            .gi_out = o.gi,
            .side_out = o.side,
            .fixup = graph::create_buffer(g, "GiFixup",
                                          {(u64_t(TAU_GI_FIXUP_HEADER) + u64_t(extent.width) * extent.height) * 4}),
            .scale = scale,
            .n_max = n_max,
            .n_dyn = n_dyn,
            .view_hash = view.name_hash,
        };
        pass = graph::add_pass(g, "GiUpscaleClear", &record_fixup_clear, up.fixup);
        graph::use(g, pass, up.fixup, access_e::TRANSFER_DST);
        const auto upscale_reads = [&](graph::pass_h ps)
        {
            for (const graph::image_h im : {up.sh, up.l1, up.guide, up.aux, up.normal, up.material, up.motion})
            {
                graph::use(g, ps, im, access_e::STORAGE_READ);
            }
            graph::use(g, ps, up.depth, access_e::SAMPLED);
            if (up.gi_in.valid())
            {
                graph::use(g, ps, up.prev_depth, access_e::SAMPLED);
                for (const graph::image_h im : {up.prev_normal, up.gi_in, up.side_in})
                {
                    graph::use(g, ps, im, access_e::STORAGE_READ);
                }
            }
            graph::use(g, ps, up.gi_out, access_e::STORAGE_WRITE);
            graph::use(g, ps, up.side_out, access_e::STORAGE_WRITE);
        };
        pass = graph::add_pass(g, "GiUpscale", &record_upscale, up);
        upscale_reads(pass);
        graph::use(g, pass, up.fixup, access_e::STORAGE_READ_WRITE);
        // reads no GI: fills the gap before the fixup's barrier
        gi_occlusion::build(g, t, view);
        pass = graph::add_pass(g, "GiUpscaleFixup", &record_fixup, up);
        upscale_reads(pass);
        graph::use(g, pass, up.fixup, access_e::INDIRECT);
        graph::use(g, pass, up.fixup, access_e::STORAGE_READ);
        gi::use(g, pass, t);
        g_hist = {view.name_hash, scale, extent, now, noise_frame, g_hist.n_cap};
    }

    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
    {
        const frame::targets_t::gi_screen_t& o = t.gi_screen;
        if (o.lit_from_gather)
        {
            graph::use(g, pass, o.sh, graph::access_e::STORAGE_READ);
            graph::use(g, pass, o.l1, graph::access_e::STORAGE_READ);
        }
        else if (o.gi.valid())
        {
            graph::use(g, pass, o.gi, graph::access_e::STORAGE_READ);
            graph::use(g, pass, o.side, graph::access_e::STORAGE_READ);
            use_occlusion(g, pass, t);
        }
    }

    gpu::ScreenAmbientRefs ambient_refs(const graph::graph_t& g, const frame::targets_t::gi_screen_t& s)
    {
        gpu::ScreenAmbientRefs a = {};
        if (s.lit_from_gather)
        {
            a.gather_sh = graph::storage_id(g, s.sh);
            a.gather_l1 = graph::storage_id(g, s.l1);
            a.gather_scale = s.scale;
        }
        else if (s.gi.valid())
        {
            a.gi = graph::storage_id(g, s.gi);
            a.gi_side = graph::storage_id(g, s.side);
            if (s.occlusion.valid())
            {
                a.occlusion = graph::storage_id(g, s.occlusion);
                a.occlusion_guide = graph::storage_id(g, s.occlusion_guide);
                a.occlusion_scale = s.occlusion_scale;
            }
        }
        return a;
    }

    bool is_view(frame::debug_view_e view)
    {
        using e = frame::debug_view_e;
        return view == e::GI_ONLY || view == e::GI_GATHER || view == e::GI_GATHER_SOURCE || view == e::GI_OCCLUSION;
    }

    bool is_raw_view(frame::debug_view_e view)
    { return view == frame::debug_view_e::GI_GATHER_SOURCE || view == frame::debug_view_e::GI_OCCLUSION; }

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
        const view_pass_t data = {
            .sh = o.sh,
            .l1 = o.l1,
            .aux = o.aux,
            .color = color,
            .normal = t.gbuffer.normal,
            .depth = t.scene_depth,
            .gi = o.gi,
            .occlusion = o.occlusion,
            .occlusion_guide = o.occlusion_guide,
            .occlusion_scale = o.occlusion_scale,
            .scale = o.scale,
            .view = static_cast<u32_t>(view),
            .view_hash = view_hash,
        };
        const graph::pass_h pass = graph::add_pass(g, "GiScreenView", &record_view, data);
        for (const graph::image_h im :
             {data.sh, data.l1, data.aux, data.normal, data.gi, data.occlusion, data.occlusion_guide})
        {
            if (im.valid()) { graph::use(g, pass, im, access_e::STORAGE_READ); }
        }
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, color, access_e::STORAGE_WRITE);
        sky::use(g, pass, t.sky);
    }
} // namespace tau::renderer::gi_screen
