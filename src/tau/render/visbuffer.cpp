#include "visbuffer.h"

#include "tau/render/classes.h"
#include "tau/render/decals.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/rebase.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sway.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::visbuffer
{
    namespace
    {
        constexpr const char* PREPASS_PATH = "engine://assets/shaders/vis_prepass.slang";
        constexpr const char* VIEW_PATH = "engine://assets/shaders/vis_view.slang";
        constexpr const char* RESOLVE_PATH = "engine://assets/shaders/vis_resolve.slang";
        pipelines::pipeline_h g_opaque;
        pipelines::family_h g_masked;
        // a region's (regions.h): clipped at its exit, kept to its pixels
        pipelines::pipeline_h g_opaque_region;
        pipelines::family_h g_masked_region;
        // TAU_INSTANCE_CLIPPED instances: their plane too (the view's own, a region's)
        pipelines::pipeline_h g_clipped;
        pipelines::pipeline_h g_clipped_region;
        pipelines::pipeline_h g_view;
        pipelines::pipeline_h g_classify;
        pipelines::pipeline_h g_tile_args;
        // switch: the decals
        pipelines::family_h g_plain;
        pipelines::family_h g_resolve;
        pipelines::pipeline_h g_decal_view;
        pipelines::pipeline_h g_light_grid_view;
        pipelines::pipeline_h g_pick;
        pipelines::pipeline_h g_gbuffer_view;

        enum class resolve_step_e : u32
        {
            CLASSIFY,
            ARGS,
            RESOLVE,
        };

        struct resolve_pass_t
        {
            resolve_step_e step = resolve_step_e::CLASSIFY;
            graph::buffer_h clusters;
            graph::buffer_h tiles;
            graph::image_h vis;
            frame::view_targets_t::gbuffer_t gbuffer;
            graph::image_h depth;
            decals::view_t decals;
            u32 max_tiles = 0;
            u32 plain_list = 0;
            u32 view_hash = 0;
            u32 tiles_x = 0;
            u32 tiles_y = 0;
            // the clusters resolved; a region's classify over its rectangle (its RegionCount in counts)
            u32 cluster_lo = 0;
            u32 cluster_hi = ~0u;
            graph::buffer_h region_counts;
            u32 region = 0;
            // the world has something that sways: tile lists for it
            bool sways = false;
        };

        struct pick_pass_t
        {
            graph::buffer_h clusters;
            graph::image_h vis;
            graph::image_h result;
            u32 x = 0;
            u32 y = 0;
            graph::image_h depth;
            graph::image_h normal;
            // the transparent instances drawn: a ray for them
            bool transparent = false;
            u32 view_hash = 0;
            // VisPickRegion per region id - 1, 0: none
            VkDeviceAddress regions = 0;
            graph::buffer_h planes;
        };

        struct gbuffer_view_pass_t
        {
            frame::view_targets_t::gbuffer_t gbuffer;
            graph::image_h depth;
            graph::image_h prev_depth;
            graph::image_h prev_normal;
            decals::view_t decals;
            frame::world_targets_t::lights_t lights;
            bool history = false;
            graph::image_h color;
            u32 view = 0;
            u32 view_hash = 0;
        };

        struct prepass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            graph::buffer_h clips;
            VkDeviceAddress buckets = 0;
            u32 mesh_groups_x = 0;
            u32 phase = 0;
            u32 view_hash = 0;
            u32 capacity[TAU_CULL_BUCKETS] = {};
            // a region's prepass: its id, exit plane and the region image
            u32 region = 0;
            vec4 clip;
            graph::image_h region_ids;
        };

        struct view_pass_t
        {
            graph::buffer_h clusters;
            graph::image_h vis;
            graph::image_h depth;
            graph::image_h color;
            u32 view = 0;
            u32 view_hash = 0;
        };

        void record_prepass(const graph::record_ctx_t& rc, const void* data)
        {
            const prepass_t& p = *static_cast<const prepass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::VisParams params = {
                .clusters = graph::address(g, p.clusters),
                .counters = graph::address(g, p.counters),
                .buckets = p.buckets,
                .mesh_groups_x = p.mesh_groups_x,
                .clip = p.clip,
                .region = p.region,
                .region_ids = p.region != 0 ? graph::storage_id(g, p.region_ids) : 0u,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            geometry_cull::draw_buckets(rc, {
                                                .opaque = p.region != 0 ? g_opaque_region : g_opaque,
                                                .masked = p.region != 0 ? g_masked_region : g_masked,
                                                .clipped = p.region != 0 ? g_clipped_region : g_clipped,
                                                .clips = graph::address(g, p.clips),
                                                .counters = p.counters,
                                                .params = params_address,
                                                .capacity = p.capacity,
                                                .phase = p.phase,
                                                .globals = frame::view_globals_offset(p.view_hash),
                                                .raster_modes = true,
                                            });
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::VisViewParams params = {
                .clusters = graph::address(g, v.clusters),
                .vis = graph::storage_id(g, v.vis),
                .depth = graph::sampled_id(g, v.depth),
                .color = graph::storage_id(g, v.color),
                .view = v.view,
            };
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        void record_resolve(const graph::record_ctx_t& rc, const void* data)
        {
            const resolve_pass_t& r = *static_cast<const resolve_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::VisResolveParams p = {
                .clusters = graph::address(g, r.clusters),
                .tiles = graph::address(g, r.tiles),
                .vis = graph::storage_id(g, r.vis),
                .albedo = graph::storage_id(g, r.gbuffer.albedo),
                .normal = graph::storage_id(g, r.gbuffer.normal),
                .material = graph::storage_id(g, r.gbuffer.material),
                .emissive = graph::storage_id(g, r.gbuffer.emissive),
                .motion = graph::storage_id(g, r.gbuffer.motion),
                .max_tiles = r.max_tiles,
                .list = 0,
                .plain_list = r.plain_list,
                .max_dispatch = geometry_cull::max_dispatch(),
                .depth = graph::sampled_id(g, r.depth),
                .tile_list = 0,
                .decals = decals::refs(g, r.decals),
                .cluster_lo = r.cluster_lo,
                .cluster_hi = r.cluster_hi,
                .region = 0,
                .sways = r.sways ? 1u : 0u,
            };
            const u64 count_offset = u64(r.region - (r.region != 0 ? 1 : 0)) * sizeof(gpu::RegionCount);
            if (r.region != 0) { p.region = graph::address(g, r.region_counts) + count_offset; }
            const u32 globals = frame::view_globals_offset(r.view_hash);
            if (r.step == resolve_step_e::CLASSIFY || r.step == resolve_step_e::ARGS)
            {
                const bool classify = r.step == resolve_step_e::CLASSIFY;
                if (!pipelines::bind(rc, classify ? g_classify : g_tile_args, globals, upload_params(p))) { return; }
                // a region's: the tiles of its rectangle (none when it is empty)
                if (classify && r.region != 0)
                {
                    vkCmdDispatchIndirect(rc.cmd, graph::buffer(g, r.region_counts),
                                          count_offset + offsetof(gpu::RegionCount, args));
                    return;
                }
                vkCmdDispatch(rc.cmd, classify ? r.tiles_x : 1, classify ? r.tiles_y : 1, 1);
                return;
            }
            // one dispatch per list: they write disjoint pixels; the tiles a decal touches after the rest
            const VkBuffer args = graph::buffer(g, r.tiles);
            const u32 lists = r.plain_list + 1;
            for (u32 tile_list = 0; tile_list < TAU_VIS_SETS * lists; tile_list++)
            {
                const u32 list = tile_list % lists;
                // the kernels' switches: decals, sways
                const u32 switches = tile_list / lists;
                if (((switches & 1u) != 0 && r.decals.count == 0) || ((switches & 2u) != 0 && !r.sways)) { continue; }
                const pipelines::pipeline_h pipeline = list < r.plain_list
                                                           ? pipelines::kernel(g_resolve, switches, list)
                                                           : pipelines::kernel(g_plain, switches);
                p.list = list;
                p.tile_list = tile_list;
                if (!pipelines::bind(rc, pipeline, globals, upload_params(p))) { continue; }
                vkCmdDispatchIndirect(rc.cmd, args, (TAU_VIS_TILES_ARGS + tile_list * 3) * 4);
            }
        }

        void record_tiles_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h tiles = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, tiles), 0, TAU_VIS_TILES_HEADER * 4, 0);
        }

        void record_pick(const graph::record_ctx_t& rc, const void* data)
        {
            const pick_pass_t& k = *static_cast<const pick_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::VisPickParams p = {
                .clusters = graph::address(g, k.clusters),
                .vis = graph::storage_id(g, k.vis),
                .result = graph::storage_id(g, k.result),
                .x = k.x,
                .y = k.y,
                .depth = graph::sampled_id(g, k.depth),
                .transparent = k.transparent ? 1u : 0u,
                .regions = k.regions,
                .planes = k.planes.valid() ? graph::address(g, k.planes) : 0,
                .normal = graph::storage_id(g, k.normal),
            };
            if (!pipelines::bind(rc, g_pick, frame::view_globals_offset(k.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, 1, 1, 1);
        }

        void record_gbuffer_view(const graph::record_ctx_t& rc, const void* data)
        {
            const gbuffer_view_pass_t& v = *static_cast<const gbuffer_view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GbufferViewParams p = {
                .albedo = graph::storage_id(g, v.gbuffer.albedo),
                .normal = graph::storage_id(g, v.gbuffer.normal),
                .material = graph::storage_id(g, v.gbuffer.material),
                .emissive = graph::storage_id(g, v.gbuffer.emissive),
                .motion = graph::storage_id(g, v.gbuffer.motion),
                .color = graph::storage_id(g, v.color),
                .view = v.view,
                .depth = graph::sampled_id(g, v.depth),
                .prev_depth = v.history ? graph::sampled_id(g, v.prev_depth) : 0u,
                .prev_normal = v.history ? graph::storage_id(g, v.prev_normal) : 0u,
                .history_valid = v.history ? 1u : 0u,
                .decals = decals::refs(g, v.decals),
                .lights = light_grid::refs(g, v.lights),
            };
            const pipelines::pipeline_h pipeline = v.view == TAU_DEBUG_VIEW_VIS_DECALS   ? g_decal_view
                                                   : v.view == TAU_DEBUG_VIEW_LIGHT_GRID ? g_light_grid_view
                                                                                         : g_gbuffer_view;
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        void use_gbuffer(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t::gbuffer_t& gb,
                         graph::access_e access)
        {
            for (const graph::image_h h : {gb.albedo, gb.normal, gb.material, gb.emissive, gb.motion})
            {
                graph::use(g, pass, h, access);
            }
        }

        // how many sets of tile lists the classify may fill
        u32 list_sets(const resolve_pass_t& r) { return r.sways ? TAU_VIS_SETS : r.decals.count != 0 ? 2 : 1; }

        // classify the tiles, then resolve each class's
        void add_resolve(graph::graph_t& g, frame::view_targets_t& t, const geometry_cull::view_t& c,
                         const decals::view_t& dv, VkExtent2D extent, u32 cluster_hi, bool sways)
        {
            frame::view_targets_t::gbuffer_t& gb = t.gbuffer;
            const auto image = [&](const char* name, VkFormat format, bool srgb = false)
            {
                return graph::create_image(
                    g, name, {.format = format, .width = extent.width, .height = extent.height, .sampled_alias = srgb});
            };
            gb.albedo = image("GBufferAlbedo", VK_FORMAT_R8G8B8A8_UNORM, true);
            // last frame's beside it (a FULL view); transfer both ways for G-buffer dumps and loads
            const graph::image_desc_t normal_desc = {.format = VK_FORMAT_R16G16B16A16_SNORM,
                                                     .width = extent.width,
                                                     .height = extent.height,
                                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                              VK_IMAGE_USAGE_TRANSFER_DST_BIT};
            if (t.settings->level == view_level_e::FULL)
            {
                const history::pair_t normal = history::persistent_pair(g, t.history, "GBufferNormal", normal_desc);
                gb.normal = normal.current;
                t.prev.normal = normal.previous;
                if (normal.valid) { rebase::add_normals(g, t, normal.previous); }
            }
            else
            {
                gb.normal = graph::create_image(g, "GBufferNormal", normal_desc);
            }
            gb.material = image("GBufferMaterial", VK_FORMAT_R8G8_UNORM);
            gb.emissive = image("GBufferEmissive", VK_FORMAT_B10G11R11_UFLOAT_PACK32);
            gb.motion = image("GBufferMotion", VK_FORMAT_R16G16_SFLOAT);

            resolve_pass_t r;
            r.clusters = c.clusters;
            r.vis = t.vis;
            r.gbuffer = gb;
            r.tiles_x = (extent.width + TAU_VIS_TILE - 1) / TAU_VIS_TILE;
            r.tiles_y = (extent.height + TAU_VIS_TILE - 1) / TAU_VIS_TILE;
            r.max_tiles = r.tiles_x * r.tiles_y;
            r.plain_list = std::min(classes::count(), TAU_MATERIAL_CLASS_MAX);
            r.view_hash = c.view_hash;
            r.depth = t.scene_depth;
            r.decals = dv;
            r.cluster_hi = cluster_hi;
            r.sways = sways;
            const u64 lists = u64(r.plain_list + 1) * list_sets(r);
            r.tiles = graph::create_buffer(g, "VisTiles", {(u64(TAU_VIS_TILES_HEADER) + lists * r.max_tiles) * 4});
            t.vis_tiles = {r.tiles, r.max_tiles, r.plain_list, dv.count != 0, sways};

            const graph::buffer_h tiles = r.tiles;
            graph::pass_h pass = graph::add_pass(g, "VisTilesClear", &record_tiles_clear, tiles);
            graph::use(g, pass, r.tiles, graph::access_e::TRANSFER_DST);

            r.step = resolve_step_e::CLASSIFY;
            pass = graph::add_pass(g, "VisClassify", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            decals::use(g, pass, dv);
            use_gbuffer(g, pass, gb, graph::access_e::STORAGE_WRITE);

            r.step = resolve_step_e::ARGS;
            pass = graph::add_pass(g, "VisTileArgs", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ_WRITE);

            r.step = resolve_step_e::RESOLVE;
            pass = graph::add_pass(g, "VisResolve", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::INDIRECT);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.parts, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ);
            decals::use(g, pass, dv);
            use_gbuffer(g, pass, gb, graph::access_e::STORAGE_WRITE);
        }

        // a region's clusters [lo, hi) through its camera: its classify over its rectangle (the view's took the empty
        // pixels and lists the region's for the shaded classes' lighting), its own tile lists
        void add_region_resolve(graph::graph_t& g, const frame::view_targets_t& t, const geometry_cull::view_t& c,
                                const decals::view_t& dv, VkExtent2D extent, const regions::region_t& region, u32 lo,
                                u32 hi)
        {
            resolve_pass_t r;
            r.clusters = c.clusters;
            r.vis = t.vis;
            r.gbuffer = t.gbuffer;
            r.tiles_x = (extent.width + TAU_VIS_TILE - 1) / TAU_VIS_TILE;
            r.tiles_y = (extent.height + TAU_VIS_TILE - 1) / TAU_VIS_TILE;
            r.max_tiles = r.tiles_x * r.tiles_y;
            r.plain_list = std::min(classes::count(), TAU_MATERIAL_CLASS_MAX);
            r.view_hash = c.view_hash;
            r.depth = t.scene_depth;
            r.decals = dv;
            r.cluster_lo = lo;
            r.cluster_hi = hi;
            r.region_counts = t.regions.counts;
            r.region = region.id;
            r.sways = t.vis_tiles.sway_lists;
            const u64 lists = u64(r.plain_list + 1) * list_sets(r);
            r.tiles = graph::create_buffer(g, "RegionTiles", {(u64(TAU_VIS_TILES_HEADER) + lists * r.max_tiles) * 4});

            const graph::buffer_h tiles = r.tiles;
            graph::pass_h pass = graph::add_pass(g, "RegionTilesClear", &record_tiles_clear, tiles);
            graph::use(g, pass, r.tiles, graph::access_e::TRANSFER_DST);

            r.step = resolve_step_e::CLASSIFY;
            pass = graph::add_pass(g, "RegionClassify", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, t.regions.counts, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.regions.counts, graph::access_e::INDIRECT);
            decals::use(g, pass, dv);
            use_gbuffer(g, pass, t.gbuffer, graph::access_e::STORAGE_READ_WRITE);

            r.step = resolve_step_e::ARGS;
            pass = graph::add_pass(g, "RegionTileArgs", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ_WRITE);

            r.step = resolve_step_e::RESOLVE;
            pass = graph::add_pass(g, "RegionResolve", &record_resolve, r);
            graph::use(g, pass, r.tiles, graph::access_e::INDIRECT);
            graph::use(g, pass, r.tiles, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.parts, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ);
            decals::use(g, pass, dv);
            use_gbuffer(g, pass, t.gbuffer, graph::access_e::STORAGE_READ_WRITE);
        }

        void add_prepass(graph::graph_t& g, const frame::view_targets_t& t, const geometry_cull::view_t& c, u32 phase,
                         const regions::region_t* region = nullptr)
        {
            prepass_t data;
            data.counters = c.counters;
            data.clusters = c.clusters;
            data.clips = c.clips;
            data.buckets = c.buckets;
            data.mesh_groups_x = c.mesh_groups_x;
            data.phase = phase;
            data.view_hash = c.view_hash;
            std::copy(std::begin(c.bucket_capacity), std::end(c.bucket_capacity), data.capacity);
            if (region)
            {
                data.region = region->id;
                data.clip = region->planes[0];
                data.region_ids = t.regions.ids;
            }
            const char* name = region ? (phase == 0 ? "RegionPrepass" : "RegionPrepassLate")
                                      : (phase == 0 ? "VisPrepass" : "VisPrepassLate");
            const graph::pass_h pass = graph::add_pass(g, name, &record_prepass, data);
            if (region) { graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ); }
            const graph::load_e load = phase == 0 && !region ? graph::load_e::CLEAR : graph::load_e::LOAD;
            graph::use(g, pass, t.vis, graph::access_e::COLOR_WRITE, load);
            graph::use(g, pass, t.scene_depth, graph::access_e::DEPTH_WRITE, load);
            graph::use(g, pass, c.counters, graph::access_e::INDIRECT);
            graph::use(g, pass, c.counters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.parts, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.materials, graph::access_e::STORAGE_READ);
            graph::use(g, pass, c.clips, graph::access_e::STORAGE_READ);
        }
    } // namespace

    void init()
    {
        g_opaque = pipelines::find(PREPASS_PATH, "fs_vis");
        g_masked = pipelines::find_family(PREPASS_PATH, "fs_vis_masked");
        g_opaque_region = pipelines::find(PREPASS_PATH, "fs_vis_region");
        g_masked_region = pipelines::find_family(PREPASS_PATH, "fs_vis_masked_region");
        g_clipped = pipelines::find(PREPASS_PATH, "fs_vis_clipped");
        g_clipped_region = pipelines::find(PREPASS_PATH, "fs_vis_clipped_region");
        regions::init();
        g_view = pipelines::find(VIEW_PATH, "cs_vis_view");
        g_pick = pipelines::find(VIEW_PATH, "cs_vis_pick");
        g_gbuffer_view = pipelines::find(VIEW_PATH, "cs_gbuffer_view");
        g_classify = pipelines::find(RESOLVE_PATH, "cs_vis_classify");
        g_tile_args = pipelines::find(RESOLVE_PATH, "cs_vis_args");
        g_plain = pipelines::find_family(RESOLVE_PATH, "cs_vis_resolve_plain", {"decals", "sways"});
        g_resolve = pipelines::find_family(RESOLVE_PATH, "cs_vis_resolve", {"decals", "sways"});
        g_decal_view = pipelines::find(VIEW_PATH, "cs_vis_decal_view");
        g_light_grid_view = pipelines::find(VIEW_PATH, "cs_vis_light_grid_view");
        geometry_cull::init();
    }

    void shutdown()
    {
        geometry_cull::shutdown();
        regions::shutdown();
        g_opaque = {};
        g_masked = {};
        g_opaque_region = {};
        g_masked_region = {};
        g_clipped = {};
        g_clipped_region = {};
        g_view = {};
        g_pick = {};
        g_gbuffer_view = {};
        g_classify = {};
        g_tile_args = {};
        g_plain = {};
        g_resolve = {};
        g_decal_view = {};
        g_light_grid_view = {};
    }

    namespace
    {
        bool is_vis_view(frame::debug_view_e view)
        {
            switch (view)
            {
            case frame::debug_view_e::VIS_INSTANCE:
            case frame::debug_view_e::VIS_MESHLET:
            case frame::debug_view_e::VIS_TRIANGLE:
            case frame::debug_view_e::VIS_LOD:
            case frame::debug_view_e::VIS_DEPTH:
            case frame::debug_view_e::VIS_PHASE: return true;
            default: return false;
            }
        }
    } // namespace

    void use_drawn_lod(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w,
                       const frame::view_targets_t& t)
    {
        if (!t.vis.valid() || !t.vis_clusters.valid()) { return; }
        graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.vis_clusters, graph::access_e::STORAGE_READ);
        frame::use_tables(g, pass, w);
    }

    drawn_lod_t drawn_lod(const frame::view_targets_t& t)
    {
        if (!t.vis.valid() || !t.vis_clusters.valid()) { return {}; }
        return {t.vis, t.vis_clusters};
    }

    u32 drawn_lod_vis(const graph::graph_t& g, const drawn_lod_t& d) { return graph::storage_id(g, d.vis); }

    u64 drawn_lod_clusters(const graph::graph_t& g, const drawn_lod_t& d)
    { return d.clusters.valid() ? graph::address(g, d.clusters) : 0ull; }

    namespace
    {
        bool is_gbuffer_view(frame::debug_view_e view)
        {
            switch (view)
            {
            case frame::debug_view_e::GBUFFER_ALBEDO:
            case frame::debug_view_e::GBUFFER_NORMAL:
            case frame::debug_view_e::GBUFFER_GEO_NORMAL:
            case frame::debug_view_e::GBUFFER_ROUGHNESS:
            case frame::debug_view_e::GBUFFER_METALLIC:
            case frame::debug_view_e::GBUFFER_EMISSION:
            case frame::debug_view_e::GBUFFER_MOTION:
            case frame::debug_view_e::DIR_LIGHT_HISTORY:
            case frame::debug_view_e::GI_HISTORY:
            case frame::debug_view_e::VIS_DECALS:
            case frame::debug_view_e::LIGHT_GRID: return true;
            default: return false;
            }
        }
    } // namespace

    bool build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const u32 view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        if (!scene || !t.scene_depth.valid()) { return false; }
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        // the main view's regions: their clusters after the view's in its array
        const std::span<const regions::region_t> region_list =
            t.main ? regions::list() : std::span<const regions::region_t>{};
        geometry_cull::view_t c;
        if (!geometry_cull::begin(g,
                                  {.scene = scene,
                                   .settings = t.settings,
                                   .view_hash = view_hash,
                                   .extent = extent,
                                   .cut = t.history.cut || t.history.relocated,
                                   .copies = 1 + static_cast<u32>(region_list.size())},
                                  c))
        {
            return false;
        }

        VkClearValue none = {};
        none.color.uint32[0] = TAU_VIS_NONE;
        t.vis = graph::create_image(
            g, "VisBuffer",
            {.format = VK_FORMAT_R32_UINT, .width = extent.width, .height = extent.height, .clear = none});
        t.vis_clusters = c.clusters;

        geometry_cull::cull(g, c, 0);
        add_prepass(g, t, c, 0);
        geometry_cull::build_hiz(g, c, t.scene_depth);
        geometry_cull::cull(g, c, 1);
        add_prepass(g, t, c, 1);
        geometry_cull::finish(g, c);
        // the visibility id keeps 25 bits for the cluster: every region's copy must fit
        const u32 total = c.params[0].cluster_capacity;
        const bool with_regions =
            !region_list.empty() && u64(total) * (region_list.size() + 1) <= (1ull << (32 - TAU_MESHLET_TRIANGLE_BITS));
        std::vector<std::pair<const regions::region_t*, geometry_cull::view_t>> region_culls;
        regions::begin(g, t, with_regions);
        if (t.regions.count > 0)
        {
            for (u32 level = 1; level <= regions::levels(); level++)
            {
                regions::add_mask(g, t, level, c.clusters);
                regions::add_reset(g, t, level);
                for (const regions::region_t& r : region_list)
                {
                    if (r.level != level) { continue; }
                    geometry_cull::view_t rc;
                    if (!geometry_cull::begin(g,
                                              {.scene = scene,
                                               .settings = t.settings,
                                               .view_hash = r.view_hash,
                                               .extent = extent,
                                               .cut = r.cut,
                                               .clusters = c.clusters,
                                               .base = r.id * total,
                                               .planes = r.planes,
                                               .predicate = t.regions.counts,
                                               .predicate_offset = regions::predicate_offset(r.id)},
                                              rc))
                    {
                        continue;
                    }
                    geometry_cull::cull(g, rc, 0);
                    add_prepass(g, t, rc, 0, &r);
                    geometry_cull::build_hiz(g, rc, t.scene_depth);
                    geometry_cull::cull(g, rc, 1);
                    add_prepass(g, t, rc, 1, &r);
                    geometry_cull::finish(g, rc);
                    region_culls.push_back({&r, rc});
                }
            }
        }
        const decals::view_t dv = decals::build(g, *scene, view_hash, t.view.position);
        t.decals = dv;
        if (t.main) { decals::build_regions(g, dv, t); }
        add_resolve(g, t, c, dv, extent, with_regions ? total : ~0u, sway::address(*scene) != 0);
        for (const auto& [r, rc] : region_culls)
        {
            add_region_resolve(g, t, rc, decals::of_region(dv, t, r->id), extent, *r, r->id * total,
                               (r->id + 1) * total);
        }
        regions::add_normals(g, t);

        if (is_vis_view(view) && t.scene_color.valid())
        {
            const view_pass_t data = {c.clusters, t.vis, t.scene_depth, t.scene_color, static_cast<u32>(view),
                                      view_hash};
            const graph::pass_h pass = graph::add_pass(g, "VisView", &record_view, data);
            graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, c.clusters, graph::access_e::STORAGE_READ);
        }
        if (is_gbuffer_view(view) && t.scene_color.valid())
        {
            gbuffer_view_pass_t data;
            data.gbuffer = t.gbuffer;
            data.depth = t.scene_depth;
            data.prev_depth = t.prev.depth;
            data.prev_normal = t.prev.normal;
            data.history = t.history.valid &&
                           (view == frame::debug_view_e::DIR_LIGHT_HISTORY || view == frame::debug_view_e::GI_HISTORY);
            data.decals = dv;
            data.lights = w.lights;
            data.color = t.scene_color;
            data.view = static_cast<u32>(view);
            data.view_hash = view_hash;
            const graph::pass_h pass = graph::add_pass(g, "GBufferView", &record_gbuffer_view, data);
            graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
            use_gbuffer(g, pass, t.gbuffer, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            decals::use(g, pass, dv);
            if (view == frame::debug_view_e::LIGHT_GRID) { light_grid::use(g, pass, w.lights); }
            frame::use_region_grids(g, pass, t);
            if (data.history)
            {
                graph::use(g, pass, t.prev.depth, graph::access_e::SAMPLED);
                graph::use(g, pass, t.prev.normal, graph::access_e::STORAGE_READ);
            }
        }
        return true;
    }

    graph::image_h pick(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t, u32 x,
                        u32 y, graph::buffer_h clip_planes)
    {
        if (!t.vis.valid() || !t.vis_clusters.valid() || !t.scene_depth.valid() || !t.gbuffer.normal.valid())
        {
            return {};
        }
        const VkExtent2D extent = graph::extent(g, t.vis);
        if (t.view.upscaled())
        {
            const VkExtent2D out = t.view.output_extent;
            if (x >= out.width || y >= out.height) { return {}; }
            x = static_cast<u32>((static_cast<f32>(x) + 0.5f) * static_cast<f32>(extent.width) /
                                 static_cast<f32>(out.width));
            y = static_cast<u32>((static_cast<f32>(y) + 0.5f) * static_cast<f32>(extent.height) /
                                 static_cast<f32>(out.height));
        }
        if (x >= extent.width || y >= extent.height) { return {}; }
        pick_pass_t data = {.clusters = t.vis_clusters,
                            .vis = t.vis,
                            .x = x,
                            .y = y,
                            .depth = t.scene_depth,
                            .normal = t.gbuffer.normal,
                            .transparent = t.settings->debug.lighting.transparency,
                            .view_hash = t.view.name_hash};
        data.result =
            graph::create_image(g, "VisPick", {.format = VK_FORMAT_R32_UINT, .width = TAU_VIS_PICK_WORDS, .height = 1});
        data.planes = clip_planes;
        // a region's pixels pick the surface they show through in the view's own world
        const std::span<const regions::region_t> list = regions::list();
        if (t.regions.ids.valid() && !list.empty())
        {
            std::vector<gpu::VisPickRegion> rows(list.size());
            for (size_t i = 0; i < list.size(); i++)
            {
                const regions::region_t* r = &list[i];
                while (r->parent != 0 && r->parent <= list.size()) { r = &list[r->parent - 1]; }
                rows[i].plane = r->plane;
                rows[i].slot = r->first_slot;
            }
            data.regions = upload_frame_data(rows.data(), rows.size() * sizeof(gpu::VisPickRegion));
        }
        const graph::pass_h pass = graph::add_pass(g, "VisPick", &record_pick, data);
        graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
        if (data.regions != 0) { graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ); }
        graph::use(g, pass, t.vis_clusters, graph::access_e::STORAGE_READ);
        // the ray past a transparent surface
        frame::use_tables(g, pass, w);
        graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
        graph::use(g, pass, t.gbuffer.normal, graph::access_e::STORAGE_READ);
        if (clip_planes.valid()) { graph::use(g, pass, clip_planes, graph::access_e::STORAGE_READ); }
        graph::use(g, pass, data.result, graph::access_e::STORAGE_WRITE);
        return data.result;
    }
} // namespace tau::renderer::visbuffer
