#include "gi_screen.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/gi.h"
#include "tau/render/gi_occlusion.h"
#include "tau/render/history.h"
#include "tau/render/rebase.h"
#include "tau/render/regions.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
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

        // switch: the view's regions
        pipelines::family_h g_gather;
        // compat: the split gather's rays, bins, order, trace and shade; the rays and shade by the regions switch
        pipelines::pipeline_h g_gather_split[5];
        pipelines::family_h g_gather_rays;
        pipelines::family_h g_gather_shade;
        // switch: the view's regions
        pipelines::family_h g_denoise;
        pipelines::family_h g_upscale;
        pipelines::family_h g_fixup;
        pipelines::pipeline_h g_view;

        // what a view's last frame left for its histories
        struct view_state_t
        {
            u32 view_hash = 0;
            // the full-res history's frame-count cap and the cap's last value
            f32 n_cap = 1.0f;
            f32 n_max = 0.0f;
            // its denoised pair is declared (the gather view keeps it without the whole chain)
            bool allocated = false;
            // the young blur: the view's matrix last frame, the frames it has left
            mat4 young_view = mat4::zero();
            u32 young_left = 0;
            // the frames without the gather's limit left after its history started over
            u32 restart_left = 0;
        };
        history::view_map_t<view_state_t> g_views;

        struct gather_pass_t
        {
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h albedo;
            graph::image_h motion;
            // invalid: no screen reuse
            graph::image_h prev_color;
            visbuffer::drawn_lod_t lod;
            frame::view_targets_t::gi_screen_t out;
            // invalid: no history
            graph::image_h prev_sh;
            graph::image_h prev_l1;
            graph::image_h prev_guide;
            graph::image_h prev_gi;
            f32 n_max = 0.0f;
            f32 n_dyn = 0.0f;
            u32 view_hash = 0;
            u32 young = 0;
            f32 limit = TAU_GI_GATHER_LIMIT;
            // the region kernels
            bool regions = false;
        };

        gpu::GiGatherParams gather_params(const graph::graph_t& g, const gather_pass_t& d)
        {
            return {
                .clusters = visbuffer::drawn_lod_clusters(g, d.lod),
                .depth = graph::sampled_id(g, d.depth),
                .normal = graph::storage_id(g, d.normal),
                .albedo = graph::sampled_id(g, d.albedo),
                .motion = graph::storage_id(g, d.motion),
                .vis = visbuffer::drawn_lod_vis(g, d.lod),
                .prev_color = graph::sampled_id(g, d.prev_color),
                .sh = graph::storage_id(g, d.out.sh),
                .l1 = graph::storage_id(g, d.out.l1),
                .aux = graph::storage_id(g, d.out.aux),
                .guide = graph::storage_id(g, d.out.guide),
                .scale = d.out.scale,
                .young = d.young,
                .prev_sh = graph::storage_id(g, d.prev_sh),
                .prev_l1 = graph::storage_id(g, d.prev_l1),
                .prev_guide = graph::storage_id(g, d.prev_guide),
                .prev_gi = graph::storage_id(g, d.prev_gi),
                .n_max = d.n_max,
                .n_dyn = d.n_dyn,
                .limit = d.limit,
            };
        }

        void record_gather(const graph::record_ctx_t& rc, const void* data)
        {
            const gather_pass_t& d = *static_cast<const gather_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiGatherParams p = gather_params(g, d);
            if (!pipelines::bind(rc, pipelines::kernel(g_gather, d.regions ? 1u : 0u),
                                 frame::view_globals_offset(d.view_hash)))
            {
                return;
            }
            // region pixels' rays through the virtual grid's source
            pipelines::push(rc.cmd,
                            {upload_frame_data(&p, sizeof(p)), d.regions ? volumetrics::region_fog() : 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out.sh);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP,
                          (extent.height + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP, 1);
        }

        // compat: the gather split around its rays (gi_gather.slang); stage: rays, bins, order, trace, shade
        struct gather_split_t
        {
            gather_pass_t base;
            graph::buffer_h rays;
            u32 stage = 0;
        };

        void record_gather_split(const graph::record_ctx_t& rc, const void* data)
        {
            const gather_split_t& d = *static_cast<const gather_split_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiGatherSplitParams p = {gather_params(g, d.base), graph::address(g, d.rays)};
            const u32 switches = d.base.regions ? 1u : 0u;
            const pipelines::pipeline_h kernel = d.stage == 0   ? pipelines::kernel(g_gather_rays, switches)
                                                 : d.stage == 4 ? pipelines::kernel(g_gather_shade, switches)
                                                                : g_gather_split[d.stage];
            if (!pipelines::bind(rc, kernel, frame::view_globals_offset(d.base.view_hash))) { return; }
            pipelines::push(rc.cmd,
                            {upload_frame_data(&p, sizeof(p)), d.base.regions ? volumetrics::region_fog() : 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.base.out.sh);
            if (d.stage == 1) { vkCmdDispatch(rc.cmd, 1, 1, 1); }
            else if (d.stage == 3)
            {
                const u32 n = extent.width * extent.height;
                vkCmdDispatch(rc.cmd, (n + TAU_GI_GATHER_TRACE_GROUP - 1) / TAU_GI_GATHER_TRACE_GROUP, 1, 1);
            }
            else
            {
                vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP,
                              (extent.height + TAU_GI_GATHER_GROUP - 1) / TAU_GI_GATHER_GROUP, 1);
            }
        }

        // the bins' counts
        void record_gather_split_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const gather_split_t& d = *static_cast<const gather_split_t*>(data);
            const VkExtent2D extent = graph::extent(*rc.graph, d.base.out.sh);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, d.rays), u64(extent.width) * extent.height * 64,
                            TAU_GI_GATHER_BINS * 4, 0u);
        }

        struct denoise_pass_t
        {
            graph::image_h in_sh;
            graph::image_h in_l1;
            graph::image_h out_sh;
            graph::image_h out_l1;
            graph::image_h guide;
            graph::image_h aux;
            u32 axis = 0;
            u32 radius = 0;
            u32 young_radius = 0;
            u32 scale = 0;
            f32 settled = 1.0f;
            u32 view_hash = 0;
            bool regions = false;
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
                .settled = d.settled,
            };
            if (!pipelines::bind(rc, pipelines::kernel(g_denoise, d.regions ? 1u : 0u),
                                 frame::view_globals_offset(d.view_hash)))
            {
                return;
            }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out_sh);
            const u32 along = d.axis == 0 ? extent.width : extent.height;
            const u32 across = d.axis == 0 ? extent.height : extent.width;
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
            u32 scale = 0;
            f32 n_max = 0.0f;
            f32 n_dyn = 0.0f;
            u32 view_hash = 0;
            bool regions = false;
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
                .gi_in = graph::storage_id(g, d.gi_in),
                .gi_out = graph::storage_id(g, d.gi_out),
                .side_in = graph::storage_id(g, d.side_in),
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
            if (!pipelines::bind(rc, pipelines::kernel(g_upscale, d.regions ? 1u : 0u),
                                 frame::view_globals_offset(d.view_hash)))
            {
                return;
            }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(*rc.graph, d.gi_out);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_GI_UPSCALE_GROUP - 1) / TAU_GI_UPSCALE_GROUP,
                          (extent.height + TAU_GI_UPSCALE_GROUP - 1) / TAU_GI_UPSCALE_GROUP, 1);
        }

        void record_fixup(const graph::record_ctx_t& rc, const void* data)
        {
            const upscale_pass_t& d = *static_cast<const upscale_pass_t*>(data);
            const gpu::GiUpscaleParams p = upscale_params(*rc.graph, d);
            if (!pipelines::bind(rc, pipelines::kernel(g_fixup, d.regions ? 1u : 0u),
                                 frame::view_globals_offset(d.view_hash)))
            {
                return;
            }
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
            u32 occlusion_scale = 0;
            u32 scale = 0;
            u32 view = 0;
            u32 view_hash = 0;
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
                .gi = graph::storage_id(g, d.gi),
                .occlusion = graph::storage_id(g, d.occlusion),
                .occlusion_guide = graph::storage_id(g, d.occlusion_guide),
                .occlusion_scale = d.occlusion_scale,
            };
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // within TAU_GI_YOUNG_FRAMES of the view's matrix changing (any move or turn) or its history starting over
        bool young(view_state_t& vs, const frame::render_view_t& view, bool restart)
        {
            if (restart || std::memcmp(&vs.young_view, &view.view, sizeof(mat4)) != 0)
            {
                vs.young_view = view.view;
                vs.young_left = TAU_GI_YOUNG_FRAMES;
            }
            else if (vs.young_left > 0) { vs.young_left--; }
            return vs.young_left > 0;
        }

        // the limit on a ray's light: none for TAU_GI_YOUNG_FRAMES after a view's history started over (every pixel is
        // fresh, the view would fade in from black)
        f32 ray_limit(view_state_t& vs, bool restart)
        {
            if (restart) { vs.restart_left = TAU_GI_YOUNG_FRAMES; }
            else if (vs.restart_left > 0) { vs.restart_left--; }
            return vs.restart_left > 0 ? TAU_GI_RADIANCE_MAX : TAU_GI_GATHER_LIMIT;
        }

        void use_occlusion(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
        {
            if (!t.gi_screen.occlusion.valid()) { return; }
            graph::use(g, pass, t.gi_screen.occlusion, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.gi_screen.occlusion_guide, graph::access_e::STORAGE_READ);
        }
    } // namespace

    void init()
    {
        g_gather = pipelines::find_family(GATHER_PATH, "cs_gi_gather", {"regions"});
        const char* split[] = {"cs_gi_gather_rays", "cs_gi_gather_bins", "cs_gi_gather_order", "cs_gi_gather_trace",
                               "cs_gi_gather_shade"};
        // [SoftwareRaysOnly]: devices with ray queries have none
        if (!ctx.caps.ray_query)
        {
            for (u32 i = 1; i < 4; i++) { g_gather_split[i] = pipelines::find(GATHER_PATH, split[i]); }
            g_gather_rays = pipelines::find_family(GATHER_PATH, split[0], {"regions"});
            g_gather_shade = pipelines::find_family(GATHER_PATH, split[4], {"regions"});
        }
        g_denoise = pipelines::find_family(DENOISE_PATH, "cs_gi_denoise", {"regions"});
        g_upscale = pipelines::find_family(UPSCALE_PATH, "cs_gi_upscale", {"regions"});
        g_fixup = pipelines::find_family(UPSCALE_PATH, "cs_gi_upscale_fixup", {"regions"});
        g_view = pipelines::find(GATHER_PATH, "cs_gi_screen_view");
    }

    void shutdown()
    {
        g_gather = {};
        for (pipelines::pipeline_h& h : g_gather_split) { h = {}; }
        g_gather_rays = {};
        g_gather_shade = {};
        g_denoise = {};
        g_upscale = {};
        g_fixup = {};
        g_view = {};
        g_views.clear();
    }

    f32 history_n_max(u32 view_hash)
    {
        const view_state_t* vs = g_views.find(view_hash);
        return vs ? vs->n_max : 0.0f;
    }

    void release(graph::graph_t& g)
    {
        g_views.for_each(
            [&g](view_state_t& vs)
            {
                if (!vs.allocated) { return; }
                for (const char* name : {"GiDenoisedSH", "GiDenoisedL1"})
                {
                    if (graph::persistent_alive(g, name, vs.view_hash))
                    {
                        graph::release_persistent(g, name, vs.view_hash);
                    }
                }
                vs = {.view_hash = vs.view_hash};
            });
    }

    void build(graph::graph_t& g, const frame::world_targets_t& world, frame::view_targets_t& t)
    {
        const frame::render_view_t& view = t.view;
        const frame::debug_view_e debug_view = t.debug_view;
        using graph::access_e;
        t.gi_screen = {};
        const gi_settings_t& s = t.settings->graphics.gi;
        if (!s.enabled || !world.gi.cache.valid() || !t.gbuffer.normal.valid() || !t.vis.valid()) { return; }
        ZoneScoped;

        view_state_t& vs = g_views.get(view.name_hash);
        vs.view_hash = view.name_hash;
        const u32 scale = s.gather_scale;
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const u32 w = (extent.width + scale - 1) / scale;
        const u32 h = (extent.height + scale - 1) / scale;
        const auto image = [&](const char* name, VkFormat format)
        { return graph::create_image(g, name, {.format = format, .width = w, .height = h}); };
        const auto storage = [](VkFormat format, u32 width, u32 height) -> graph::image_desc_t
        { return {.format = format, .width = width, .height = height, .usage = VK_IMAGE_USAGE_STORAGE_BIT}; };

        frame::view_targets_t::gi_screen_t& o = t.gi_screen;
        o.scale = scale;
        // its view: the raw gather, no history (the chain starts over after it)
        o.lit_from_gather = debug_view == frame::debug_view_e::GI_GATHER;
        const history::pair_t guide =
            history::persistent_pair(g, t.history, "GiGatherGuide", storage(VK_FORMAT_R32_UINT, w, h));
        o.sh = image("GiGatherSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        o.l1 = image("GiGatherL1", VK_FORMAT_R16G16_SFLOAT);
        o.aux = image("GiGatherAux", VK_FORMAT_R32_UINT);
        o.guide = guide.current;
        // last frame's denoise output is this frame's gather history (read before the denoise rewrites it)
        o.denoised_sh =
            graph::persistent_image(g, "GiDenoisedSH", storage(VK_FORMAT_R16G16B16A16_SFLOAT, w, h), view.name_hash);
        o.denoised_l1 =
            graph::persistent_image(g, "GiDenoisedL1", storage(VK_FORMAT_R16G16_SFLOAT, w, h), view.name_hash);
        vs.allocated = true;
        history::pair_t gi;
        history::pair_t side;
        if (!o.lit_from_gather)
        {
            // copied by noise readbacks
            graph::image_desc_t gi_desc = storage(VK_FORMAT_R16G16B16A16_SFLOAT, extent.width, extent.height);
            gi_desc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            gi = history::persistent_pair(g, t.history, "GiScreen", gi_desc);
            side = history::persistent_pair(g, t.history, "GiScreenSide",
                                            storage(VK_FORMAT_R32_UINT, extent.width, extent.height));
            o.gi = gi.current;
            o.side = side.current;
        }
        // the chain whole last frame (the gather view declares no full-res pair: the chain starts over after it)
        const bool valid = !o.lit_from_gather && guide.valid && gi.valid && side.valid;
        // a rebased view's: the guides' normals and the denoised L1 turned into this frame's world
        if (valid)
        {
            rebase::add_guides(g, t, guide.previous);
            rebase::add_sh(g, t, o.denoised_sh, o.denoised_l1);
        }
        // the full-res history's cap: 1 as it starts over, 8 after a full lighting change (8 / the share after a
        // smaller one), one more per frame
        if (!valid) { vs.n_cap = 1.0f; }
        else
        {
            if (world.gi.light_change >= 1.0f) { vs.n_cap = 8.0f; }
            else if (world.gi.light_change > 0.0f) { vs.n_cap = std::min(vs.n_cap, 8.0f / world.gi.light_change); }
            vs.n_cap = std::min(vs.n_cap + 1.0f, 1e4f);
        }
        // the histories' seconds as frames at this frame rate
        const f32 dt = frame::history_dt();
        const f32 n_max = std::min(std::clamp(TAU_GI_HISTORY_S / dt, 8.0f, 256.0f), vs.n_cap);
        vs.n_max = n_max;
        const f32 n_dyn = std::min(std::max(TAU_GI_HISTORY_DYN_S / dt, 4.0f), n_max);
        const f32 gather_max = std::clamp(TAU_GI_GATHER_HISTORY_S / dt, 2.0f, 64.0f);
        const f32 gather_dyn = std::min(std::max(TAU_GI_HISTORY_DYN_S / dt, 2.0f), gather_max);

        gather_pass_t gp = {
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .albedo = t.gbuffer.albedo,
            .motion = t.gbuffer.motion,
            // a cut, a resize or the first frame: nothing to reuse
            .prev_color = t.prev.color,
            .lod = visbuffer::drawn_lod(t),
            .out = o,
            .prev_sh = valid ? o.denoised_sh : graph::image_h{},
            .prev_l1 = valid ? o.denoised_l1 : graph::image_h{},
            .prev_guide = valid ? guide.previous : graph::image_h{},
            .prev_gi = valid ? gi.previous : graph::image_h{},
            .n_max = gather_max,
            .n_dyn = gather_dyn,
            .view_hash = view.name_hash,
            .young = young(vs, view, !t.history.valid) ? 1u : 0u,
            .limit = ray_limit(vs, !t.history.valid),
            .regions = regions::active(t),
        };
        const auto gather_uses = [&](graph::pass_h pass)
        {
            regions::use(g, pass, t);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            // the rays through the fog
            volumetrics::use(g, pass, t);
            if (gp.regions) { volumetrics::use_region_source(g, pass); }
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
            visbuffer::use_drawn_lod(g, pass, world, t);
            // the cache and the probes; the hits' tables
            graph::use(g, pass, world.gi.cache, access_e::STORAGE_READ);
            gi::use(g, pass, world);
            sky::use(g, pass, world.sky);
            frame::use_tables(g, pass, world);
        };
        graph::pass_h pass;
        if (ctx.caps.ray_query)
        {
            pass = graph::add_pass(g, "GiGather", &record_gather, gp);
            gather_uses(pass);
        }
        else
        {
            // 64 B records a texel, the bins' counts, cursors and total, the order
            const u64 n = u64(w) * h;
            gather_split_t sp = {
                .base = gp,
                .rays = graph::create_buffer(g, "GiGatherRays", {n * 64 + (2 * TAU_GI_GATHER_BINS + 4) * 4 + n * 4}),
            };
            pass = graph::add_pass(g, "GiGatherClear", &record_gather_split_clear, sp);
            graph::use(g, pass, sp.rays, access_e::TRANSFER_DST);
            const char* names[] = {"GiGatherRays", "GiGatherBins", "GiGatherOrder", "GiGatherTrace", "GiGatherShade"};
            for (u32 stage = 0; stage < 5; stage++)
            {
                sp.stage = stage;
                pass = graph::add_pass(g, names[stage], &record_gather_split, sp);
                graph::use(g, pass, sp.rays, access_e::STORAGE_READ_WRITE);
                // the bins and the order: only the records
                if (stage == 0 || stage >= 3) { gather_uses(pass); }
            }
        }

        // the denoise: along x into a temporary, along y into the denoised pair
        const graph::image_h tmp_sh = image("GiDenoiseTmpSH", VK_FORMAT_R16G16B16A16_SFLOAT);
        const graph::image_h tmp_l1 = image("GiDenoiseTmpL1", VK_FORMAT_R16G16_SFLOAT);
        denoise_pass_t dp = {
            .guide = o.guide,
            .aux = o.aux,
            .radius = s.denoise_radius,
            .young_radius = gp.young != 0 ? TAU_GI_YOUNG_RADIUS : 0u,
            .scale = scale,
            .settled = s.denoise_settled,
            .view_hash = view.name_hash,
            .regions = regions::active(t),
        };
        for (u32 axis = 0; axis < 2; axis++)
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
            regions::use(g, pass, t);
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
                                          {(u64(TAU_GI_FIXUP_HEADER) + u64(extent.width) * extent.height) * 4}),
            .scale = scale,
            .n_max = n_max,
            .n_dyn = n_dyn,
            .view_hash = view.name_hash,
            .regions = regions::active(t),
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
            regions::use(g, ps, t);
        };
        pass = graph::add_pass(g, "GiUpscale", &record_upscale, up);
        upscale_reads(pass);
        graph::use(g, pass, up.fixup, access_e::STORAGE_READ_WRITE);
        // reads no GI: fills the gap before the fixup's barrier
        gi_occlusion::build(g, t);
        pass = graph::add_pass(g, "GiUpscaleFixup", &record_fixup, up);
        upscale_reads(pass);
        graph::use(g, pass, up.fixup, access_e::INDIRECT);
        graph::use(g, pass, up.fixup, access_e::STORAGE_READ);
        gi::use(g, pass, world);
    }

    void use_lit(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        const frame::view_targets_t::gi_screen_t& o = t.gi_screen;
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

    gpu::ScreenAmbientRefs ambient_refs(const graph::graph_t& g, const frame::view_targets_t::gi_screen_t& s)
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

    namespace
    {
        bool is_view(frame::debug_view_e view)
        {
            using e = frame::debug_view_e;
            return view == e::GI_ONLY || view == e::GI_GATHER || view == e::GI_GATHER_SOURCE || view == e::GI_OCCLUSION;
        }
    } // namespace

    void view(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const u32 view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        using graph::access_e;
        if (!is_view(view) || !t.scene_color.valid()) { return; }
        const frame::view_targets_t::gi_screen_t& o = t.gi_screen;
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
            .view = static_cast<u32>(view),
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
        sky::use(g, pass, w.sky);
    }
} // namespace tau::renderer::gi_screen
