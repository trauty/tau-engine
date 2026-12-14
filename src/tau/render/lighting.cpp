#include "lighting.h"

#include "tau/log.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_screen.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/ltc_data.h"
#include "tau/render/materials.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/reflections.h"
#include "tau/render/sky.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/static_image.h"

#include <bit>
#include <vector>

namespace tau::renderer::lighting
{
    namespace
    {
        constexpr const char* DIRECT_PATH = "engine://assets/shaders/direct_light.slang";

        // the switches: area lights (1), the medium (2), dense volumes in the scene (4), untested lights around the
        // view (8)
        constexpr u32 AREA = 1u;
        constexpr u32 MEDIUM = 2u;
        constexpr u32 DENSE = 4u;
        constexpr u32 UNTESTED = 8u;
        pipelines::family_h g_direct;
        // a shaded class's pixels through its shade()
        pipelines::family_h g_shade;

        static_image::image_t g_ltc;

        struct direct_pass_t
        {
            frame::view_targets_t::gbuffer_t gbuffer;
            frame::world_targets_t::lights_t lights;
            frame::view_targets_t::vis_tiles_t tiles;
            graph::image_h vis;
            graph::buffer_h clusters;
            graph::image_h dir_light_vis;
            graph::image_h depth;
            graph::image_h out;
            // the ray shadows' drawn level
            visbuffer::drawn_lod_t lod;
            // the screen GI as the ambient's light (the raw gather under its view), invalid: the probes
            frame::view_targets_t::gi_screen_t gather;
            // invalid: none
            graph::image_h refl;
            u32 view_hash = 0;
            // the switches: some slot holds an area light, some light reaches into the medium, dense volumes
            u32 switches = 0;
            // DirectLight: the shaded classes' pixels are DirectShade's; DirectShade: this pass
            bool shade = false;
        };

        void fill_common(const graph::graph_t& g, const direct_pass_t& d, gpu::DirectLightParams& p)
        {
            p.vis = visbuffer::drawn_lod_vis(g, d.lod);
            p.clusters = visbuffer::drawn_lod_clusters(g, d.lod);
            p.refl = graph::storage_id(g, d.refl);
            p.ambient = gi_screen::ambient_refs(g, d.gather);
        }

        // a shaded class with a material in use
        bool shades(u32 cls) { return classes::shaded(cls) && (materials::class_mask() >> cls & 1u) != 0; }

        // every shaded class in use has its kernel (else the plain pass lights their pixels); false: none in use
        bool shade_ready(u32 class_count, u32 switches)
        {
            bool any = false;
            for (u32 cls = 0; cls < class_count; cls++)
            {
                if (!shades(cls)) { continue; }
                if (pipelines::get(pipelines::kernel(g_shade, switches, cls)) == VK_NULL_HANDLE) { return false; }
                any = true;
            }
            return any;
        }

        void record_direct(const graph::record_ctx_t& rc, const void* data)
        {
            const direct_pass_t& d = *static_cast<const direct_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::DirectLightParams p = {
                .albedo = graph::sampled_id(g, d.gbuffer.albedo),
                .normal = graph::storage_id(g, d.gbuffer.normal),
                .material = graph::storage_id(g, d.gbuffer.material),
                .emissive = graph::storage_id(g, d.gbuffer.emissive),
                .depth = graph::sampled_id(g, d.depth),
                .out_hdr = graph::storage_id(g, d.out),
                .dir_light_vis = graph::storage_id(g, d.dir_light_vis),
                .skip_shaded = d.shade ? 1u : 0u,
                .lights = light_grid::refs(g, d.lights),
            };
            fill_common(g, d, p);
            const u32 globals = frame::view_globals_offset(d.view_hash);
            if (!pipelines::bind(rc, pipelines::kernel(g_direct, d.switches), globals)) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // per shaded class a dispatch over each of its tile lists (the resolve's indirect arguments)
        void record_shade(const graph::record_ctx_t& rc, const void* data)
        {
            const direct_pass_t& d = *static_cast<const direct_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::DirectLightParams p = {
                .albedo = graph::sampled_id(g, d.gbuffer.albedo),
                .normal = graph::storage_id(g, d.gbuffer.normal),
                .material = graph::storage_id(g, d.gbuffer.material),
                .emissive = graph::storage_id(g, d.gbuffer.emissive),
                .depth = graph::sampled_id(g, d.depth),
                .out_hdr = graph::storage_id(g, d.out),
                .dir_light_vis = graph::storage_id(g, d.dir_light_vis),
                .skip_shaded = 1u,
                .lights = light_grid::refs(g, d.lights),
                .tiles = graph::address(g, d.tiles.tiles),
                .clusters = graph::address(g, d.clusters),
                .vis = graph::storage_id(g, d.vis),
                .max_tiles = d.tiles.max_tiles,
                .max_dispatch = geometry_cull::max_dispatch(),
            };
            fill_common(g, d, p);
            const u32 globals = frame::view_globals_offset(d.view_hash);
            const VkBuffer args = graph::buffer(g, d.tiles.tiles);
            const u32 lists = d.tiles.plain_list + 1;
            for (u32 cls = 0; cls < d.tiles.plain_list; cls++)
            {
                if (!shades(cls)) { continue; }
                if (!pipelines::bind(rc, pipelines::kernel(g_shade, d.switches, cls), globals)) { continue; }
                for (u32 half = 0; half < (d.tiles.decal_lists ? 2u : 1u); half++)
                {
                    p.list = cls;
                    p.tile_list = cls + half * lists;
                    pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
                    vkCmdDispatchIndirect(rc.cmd, args, (TAU_VIS_TILES_ARGS + p.tile_list * 3) * 4);
                }
            }
        }

        // the LTC table: TAU_LTC_SIZE^2 inverse matrices on the left half, the amplitudes on the right, RGBA16F
        void create_ltc()
        {
            constexpr u32 N = TAU_LTC_SIZE;
            const auto half = [](f32 v) { return std::bit_cast<u16>(static_cast<_Float16>(v)); };
            std::vector<u16> texels(size_t(2) * N * N * 4, 0);
            for (u32 y = 0; y < N; ++y)
            {
                for (u32 x = 0; x < N; ++x)
                {
                    const u32 i = y * N + x;
                    u16* m = texels.data() + (y * 2 * N + x) * 4;
                    u16* a = m + N * 4;
                    for (u32 c = 0; c < 4; ++c) { m[c] = half(ltc_data::INV_MATRIX[i * 4 + c]); }
                    a[0] = half(ltc_data::AMPLITUDE[i * 2 + 0]);
                    a[1] = half(ltc_data::AMPLITUDE[i * 2 + 1]);
                }
            }
            g_ltc = static_image::create(
                {
                    .name = "LTC table", .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {2 * N, N, 1}
            },
                {reinterpret_cast<const u8*>(texels.data()), texels.size() * sizeof(u16)});
            if (!g_ltc.valid()) { TAU_LOG_ERROR("RENDERER", "No LTC table: area lights stay dark"); }
        }
    } // namespace

    void init()
    {
        g_direct = pipelines::find_family(DIRECT_PATH, "cs_direct_light", {"area", "medium", "dense", "untested"});
        g_shade = pipelines::find_family(DIRECT_PATH, "cs_direct_shade", {"area", "medium", "dense", "untested"});
        create_ltc();
    }

    void shutdown()
    {
        g_direct = {};
        g_shade = {};
        static_image::destroy(g_ltc);
    }

    u32 ltc_lut() { return g_ltc.id(); }

    bool build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t)
    {
        const u32 view_hash = t.view.name_hash;
        if (!t.gbuffer.albedo.valid() || !t.scene_color.valid()) { return false; }
        const bool area = (w.lights.flags & TAU_LIGHT_REFS_AREA) != 0u && w.lights.count > 0;
        const bool medium = w.lights.count > 0 && volumetrics::lights_in_medium();
        const u32 switches = (area ? AREA : 0u) | (medium ? MEDIUM : 0u) | (volumetrics::dense_media() ? DENSE : 0u) |
                             (light_shadows::untested_in_view(w, view_hash) ? UNTESTED : 0u);
        const bool shade = t.vis_tiles.tiles.valid() && t.vis.valid() && shade_ready(t.vis_tiles.plain_list, switches);
        direct_pass_t data = {
            .gbuffer = t.gbuffer,
            .lights = w.lights,
            .tiles = t.vis_tiles,
            .vis = t.vis,
            .clusters = t.vis_clusters,
            .dir_light_vis = t.dir_light.vis,
            .depth = t.scene_depth,
            .out = t.scene_color,
            .lod = visbuffer::drawn_lod(t),
            .gather = t.gi_screen,
            .refl = t.reflections.out,
            .view_hash = view_hash,
            .switches = switches,
            .shade = shade,
        };
        const auto uses = [&](graph::pass_h pass)
        {
            // the shadow rays' alpha test, the shaded classes' rows
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            volumetrics::use_media(g, pass);
            sky::use(g, pass, w.sky);
            gi::use(g, pass, w);
            gi_screen::use_lit(g, pass, t);
            reflections::use_lit(g, pass, t);
            reflection_probes::use(g, pass, w);
            visbuffer::use_drawn_lod(g, pass, w, t);
            if (t.dir_light.vis.valid()) { graph::use(g, pass, t.dir_light.vis, graph::access_e::STORAGE_READ); }
            for (const graph::image_h h : {t.gbuffer.normal, t.gbuffer.material, t.gbuffer.emissive})
            {
                graph::use(g, pass, h, graph::access_e::STORAGE_READ);
            }
            // decoded by the sRGB view
            graph::use(g, pass, t.gbuffer.albedo, graph::access_e::SAMPLED);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        };
        uses(graph::add_pass(g, "DirectLight", &record_direct, data));
        if (!shade) { return true; }

        const graph::pass_h pass = graph::add_pass(g, "DirectShade", &record_shade, data);
        uses(pass);
        graph::use(g, pass, t.vis_tiles.tiles, graph::access_e::INDIRECT);
        graph::use(g, pass, t.vis_tiles.tiles, graph::access_e::STORAGE_READ);
        return true;
    }
} // namespace tau::renderer::lighting
