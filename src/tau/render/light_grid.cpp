#include "light_grid.h"

#include "tau/log.h"
#include "tau/render/light_shadows.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <utility>

namespace tau::renderer::light_grid
{
    namespace
    {
        constexpr const char* GRID_PATH = "engine://assets/shaders/light_grid.slang";

        struct grid_pass_t
        {
            frame::world_targets_t::lights_t lights;
            graph::buffer_h counters;
            // the crowded blocks, invalid: no more lights than a cell holds
            graph::buffer_h crowded;
            u32 flags = 0;
            u32 view_hash = 0;
        };

        constexpr u32 GRID_BLOCKS = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;

        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_grid_crowded;
        pipelines::pipeline_h g_clearance;
        pipelines::family_h g_tiles;
        pipelines::family_h g_tiles_pick;
        u32 g_slots = 0;
        // the light count build_kept's grid was built with
        u32 g_kept_count = 0;
        bool g_slots_reported = false;
        bool g_culling_reported = false;

        bool bind_grid(const graph::record_ctx_t& rc, const grid_pass_t& p, pipelines::pipeline_h kernel)
        {
            const gpu::LightGridParams params = {
                // a crowded cell keeps its lights while they flicker
                .lights = steady_refs(*rc.graph, p.lights),
                .counters = graph::address(*rc.graph, p.counters),
                .crowded = p.crowded.valid() ? graph::address(*rc.graph, p.crowded) : 0,
                .flags = p.flags,
            };
            if (!pipelines::bind(rc, kernel, frame::view_globals_offset(p.view_hash))) { return false; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            return true;
        }

        void record_crowded_clear(const graph::record_ctx_t& rc, const void* data)
        { graph::clear_lists(rc, static_cast<const grid_pass_t*>(data)->crowded, 1); }

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            if (!bind_grid(rc, *static_cast<const grid_pass_t*>(data), g_grid)) { return; }
            vkCmdDispatch(rc.cmd, GRID_BLOCKS, GRID_BLOCKS, GRID_BLOCKS * TAU_WORLD_GRID_CASCADES);
        }

        void record_grid_crowded(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& p = *static_cast<const grid_pass_t*>(data);
            if (!bind_grid(rc, p, g_grid_crowded)) { return; }
            vkCmdDispatchIndirect(rc.cmd, graph::buffer(*rc.graph, p.crowded), 0);
        }

        struct clearance_pass_t
        {
            graph::buffer_h lights;
            graph::buffer_h out;
            u32 count = 0;
            u32 view_hash = 0;
        };

        void record_clearance(const graph::record_ctx_t& rc, const void* data)
        {
            const clearance_pass_t& c = *static_cast<const clearance_pass_t*>(data);
            const gpu::LightClearanceParams params = {
                .lights = graph::address(*rc.graph, c.lights),
                .out = graph::address(*rc.graph, c.out),
                .count = c.count,
            };
            if (!pipelines::bind(rc, g_clearance, frame::view_globals_offset(c.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, c.count, 1, 1);
        }

        struct tiles_pass_t
        {
            frame::world_targets_t::lights_t lights;
            graph::image_h depth;
            graph::image_h normal;
            graph::buffer_h out;
            // build_tiles' rays
            graph::buffer_h rays;
            // the tiles to test, invalid: all of them
            graph::buffer_h picked;
            // TAU_LIGHT_TILES_*
            u32 flags = 0;
            bool regions = false;
            u32 view_hash = 0;
        };

        gpu::LightTilesParams tiles_params(const graph::graph_t& g, const tiles_pass_t& p)
        {
            return {
                .lights = refs(g, p.lights),
                .out = graph::address(g, p.out),
                .rays = graph::address(g, p.rays),
                .picked = graph::address(g, p.picked),
                .depth = graph::sampled_id(g, p.depth),
                .normal = graph::storage_id(g, p.normal),
                .flags = p.flags,
            };
        }

        void record_picked_clear(const graph::record_ctx_t& rc, const void* data)
        { graph::clear_lists(rc, static_cast<const tiles_pass_t*>(data)->picked, 1); }

        void record_pick(const graph::record_ctx_t& rc, const void* data)
        {
            const tiles_pass_t& p = *static_cast<const tiles_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            if (!pipelines::bind(rc, pipelines::kernel(g_tiles_pick, p.regions ? 1u : 0u),
                                 frame::view_globals_offset(p.view_hash), upload_params(tiles_params(g, p))))
            {
                return;
            }
            constexpr u32 GROUP = TAU_LIGHT_TILE * 8;
            const VkExtent2D extent = graph::extent(g, p.depth);
            vkCmdDispatch(rc.cmd, (extent.width + GROUP - 1) / GROUP, (extent.height + GROUP - 1) / GROUP, 1);
        }

        void record_tiles(const graph::record_ctx_t& rc, const void* data)
        {
            const tiles_pass_t& p = *static_cast<const tiles_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const u32 switches = (p.regions ? 1u : 0u) | (p.picked.valid() ? 2u : 0u);
            if (!pipelines::bind(rc, pipelines::kernel(g_tiles, switches), frame::view_globals_offset(p.view_hash),
                                 upload_params(tiles_params(g, p))))
            {
                return;
            }
            if (p.picked.valid())
            {
                vkCmdDispatchIndirect(rc.cmd, graph::buffer(g, p.picked), 0);
                return;
            }
            const VkExtent2D extent = graph::extent(g, p.depth);
            vkCmdDispatch(rc.cmd, (extent.width + TAU_LIGHT_TILE - 1) / TAU_LIGHT_TILE,
                          (extent.height + TAU_LIGHT_TILE - 1) / TAU_LIGHT_TILE, 1);
        }

        // l's grid around its centre, its stats into counters
        void add_grid(graph::graph_t& g, const frame::world_targets_t& w, const frame::world_targets_t::lights_t& l,
                      graph::buffer_h counters, graph::access_e counters_access, const char* name,
                      const char* crowded_name)
        {
            grid_pass_t data = {
                l, counters, {}, w.lighting->light_grid_culling ? 0u : TAU_LIGHT_GRID_NO_CULLING, w.main_view};
            const bool crowds = l.count > TAU_LIGHT_GRID_MAX_PER_CELL;
            if (crowds)
            {
                constexpr u64 BLOCKS = u64(GRID_BLOCKS) * GRID_BLOCKS * GRID_BLOCKS * TAU_WORLD_GRID_CASCADES;
                data.crowded = graph::create_buffer(g, "LightGridCrowded", {(TAU_LIST_HEAD + BLOCKS) * 4});
                const graph::pass_h clear = graph::add_pass(g, "LightGridCrowdedClear", &record_crowded_clear, data);
                graph::use(g, clear, data.crowded, graph::access_e::TRANSFER_DST);
            }
            graph::pass_h pass = graph::add_pass(g, name, &record_grid, data);
            graph::use(g, pass, l.steady, graph::access_e::STORAGE_READ);
            graph::use(g, pass, l.grid, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, counters, counters_access);
            if (!crowds) { return; }
            graph::use(g, pass, data.crowded, graph::access_e::STORAGE_READ_WRITE);
            pass = graph::add_pass(g, crowded_name, &record_grid_crowded, data);
            graph::use(g, pass, data.crowded, graph::access_e::INDIRECT);
            graph::use(g, pass, data.crowded, graph::access_e::STORAGE_READ);
            graph::use(g, pass, l.steady, graph::access_e::STORAGE_READ);
            graph::use(g, pass, l.grid, graph::access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, counters, graph::access_e::STORAGE_READ_WRITE);
        }

        // l's grid around its centre, no stats
        void add_grid_at(graph::graph_t& g, const frame::world_targets_t& w, const frame::world_targets_t::lights_t& l)
        {
            // the kernel counts into them: nothing reads them back
            const graph::buffer_h counters =
                graph::create_buffer(g, "LightGridAtStats", {TAU_WORLD_GRID_STAT_WORDS * sizeof(u32)});
            add_grid(g, w, l, counters, graph::access_e::STORAGE_WRITE, "LightGridAt", "LightGridAtCrowded");
        }
    } // namespace

    void init()
    {
        g_grid = pipelines::find(GRID_PATH, "cs_light_grid");
        g_grid_crowded = pipelines::find(GRID_PATH, "cs_light_grid_crowded");
        g_tiles = pipelines::find_family(GRID_PATH, "cs_light_tiles", {"regions", "listed"});
        g_tiles_pick = pipelines::find_family(GRID_PATH, "cs_light_tiles_pick", {"regions"});
        g_clearance = pipelines::find(GRID_PATH, "cs_light_clearance");
    }

    void shutdown()
    {
        g_grid = {};
        g_grid_crowded = {};
        g_clearance = {};
        g_tiles = {};
        g_tiles_pick = {};
        g_slots = 0;
    }

    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* scene, const vec3& center)
    {
        w.lights = {};
        const frame::lighting_inputs_t& in = *w.lighting;
        u32 slots = scene && in.local_lights ? scene::light_slots(*scene) : 0u;
        if (w.main) { g_slots = slots; }
        if (slots == 0)
        {
            if (w.main) { world_grid::skip_stats(world_grid::grid_e::LIGHTS); }
            return;
        }
        if (slots > TAU_LIGHT_GRID_MAX_SLOTS)
        {
            if (!std::exchange(g_slots_reported, true))
            {
                TAU_LOG_WARN("RENDERER", "{} light slots, the light grid names at most {}: the rest are not lit", slots,
                             TAU_LIGHT_GRID_MAX_SLOTS);
            }
            slots = TAU_LIGHT_GRID_MAX_SLOTS;
            if (w.main) { g_slots = slots; }
        }

        // each off period once
        if (in.light_grid_culling) { g_culling_reported = false; }
        else if (slots > TAU_LIGHT_GRID_MAX_PER_CELL && !std::exchange(g_culling_reported, true))
        {
            TAU_LOG_WARN("RENDERER",
                         "Light grid culling off with {} light slots: each cell keeps its {} most important, the "
                         "check holds up to {} slots",
                         slots, TAU_LIGHT_GRID_MAX_PER_CELL, TAU_LIGHT_GRID_MAX_PER_CELL);
        }

        w.lights.records = scene::lights(*scene);
        w.lights.shapes = scene::light_shapes(*scene);
        w.lights.steady = scene::steady_lights(*scene);
        w.lights.grid = graph::create_buffer(g, "LightGrid", {world_grid::bytes(TAU_LIGHT_GRID_CELL_WORDS)});
        w.lights.center = center;
        w.lights.count = slots;
        w.lights.flags = scene::area_lights(*scene) > 0 ? TAU_LIGHT_REFS_AREA : 0u;
        w.lights.untested_rays = in.untested_rays;
        // another world has no shadow maps: each light untested
        if (in.untested_rays > 0 && (!w.main || light_shadows::untested()))
        {
            w.lights.flags |= TAU_LIGHT_REFS_UNTESTED;
        }

        // the stats are the frame's world's; the kernel counts another world's into a buffer nothing reads
        const graph::buffer_h counters =
            w.main ? world_grid::begin_stats(g, world_grid::grid_e::LIGHTS)
                   : graph::create_buffer(g, "LightGridStats", {TAU_WORLD_GRID_STAT_WORDS * sizeof(u32)});

        // each light's distance to the nearest geometry, this frame's TLAS
        w.lights.clearance = graph::create_buffer(g, "LightClearance", {u64(slots) * 4});
        const graph::pass_h pass =
            graph::add_pass(g, "LightClearance", &record_clearance,
                            clearance_pass_t{w.lights.records, w.lights.clearance, slots, w.main_view});
        graph::use(g, pass, w.lights.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, w.lights.clearance, graph::access_e::STORAGE_WRITE);
        frame::use_tables(g, pass, w);

        add_grid(g, w, w.lights, counters,
                 w.main ? graph::access_e::STORAGE_READ_WRITE : graph::access_e::STORAGE_WRITE, "LightGrid",
                 "LightGridCrowded");
        if (w.main) { world_grid::end_stats(g, world_grid::grid_e::LIGHTS, counters); }
    }

    frame::world_targets_t::lights_t build_at(graph::graph_t& g, const frame::world_targets_t& w, const vec3& center)
    {
        frame::world_targets_t::lights_t l = w.lights;
        if (l.count == 0) { return l; }
        l.grid = graph::create_buffer(g, "LightGridAt", {world_grid::bytes(TAU_LIGHT_GRID_CELL_WORDS)});
        l.center = center;
        add_grid_at(g, w, l);
        return l;
    }

    frame::world_targets_t::lights_t build_kept(graph::graph_t& g, const frame::world_targets_t& w, const vec3& center,
                                                bool start)
    {
        frame::world_targets_t::lights_t l = w.lights;
        if (l.count == 0) { return l; }
        l.grid = graph::persistent_buffer(g, "LightGridKept", {world_grid::bytes(TAU_LIGHT_GRID_CELL_WORDS)});
        l.center = center;
        if (start || graph::restarted(g, l.grid) || l.count != g_kept_count) { add_grid_at(g, w, l); }
        g_kept_count = l.count;
        return l;
    }

    void build_regions(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        t.region_grids = {};
        for (const regions::region_t& r : regions::list())
        {
            if (!r.grids || r.id > TAU_REGIONS_MAX) { continue; }
            frame::view_targets_t::region_grids_t& rg = t.region_grids[r.id - 1];
            rg.center = r.view.position;
            if (w.lights.count > 0) { rg.lights = build_at(g, w, r.view.position).grid; }
        }
    }

    graph::buffer_h build_tiles(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
                                graph::buffer_h rays, bool untested)
    {
        const bool culled = w.lighting->light_grid_culling;
        // every pixel's word for the rays' list; else a cell's few lights are not worth the test
        const bool pick = !rays.valid();
        if (w.lights.count == 0 || (pick && (!culled || w.lights.count <= TAU_LIGHT_TILE_MANY))) { return {}; }
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const u64 tiles = u64((extent.width + TAU_LIGHT_TILE - 1) / TAU_LIGHT_TILE) *
                          ((extent.height + TAU_LIGHT_TILE - 1) / TAU_LIGHT_TILE);
        const tiles_pass_t data = {
            .lights = w.lights,
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .out = graph::create_buffer(g, "LightTiles", {tiles * TAU_LIGHT_TILE_WORDS * sizeof(u32)}),
            .rays = rays,
            .picked =
                pick ? graph::create_buffer(g, "LightTilesPicked", {(TAU_LIST_HEAD + tiles) * 4}) : graph::buffer_h{},
            .flags = (culled ? 0u : TAU_LIGHT_TILES_ALL) | (untested ? TAU_LIGHT_TILES_UNTESTED : 0u) |
                     (w.local_shadows.atlas.valid() && !light_shadows::untested_around(w, t.view.name_hash)
                          ? TAU_LIGHT_TILES_SHADOWS
                          : 0u),
            .regions = regions::active(t),
            .view_hash = t.view.name_hash,
        };
        if (pick)
        {
            const graph::pass_h clear = graph::add_pass(g, "LightTilesClear", &record_picked_clear, data);
            graph::use(g, clear, data.picked, graph::access_e::TRANSFER_DST);
            const graph::pass_h pass = graph::add_pass(g, "LightTilesPick", &record_pick, data);
            use(g, pass, w.lights);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, data.out, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, data.picked, graph::access_e::STORAGE_READ_WRITE);
            regions::use(g, pass, t);
            frame::use_region_grids(g, pass, t);
        }
        const graph::pass_h pass = graph::add_pass(g, "LightTiles", &record_tiles, data);
        if (pick)
        {
            graph::use(g, pass, data.picked, graph::access_e::INDIRECT);
            graph::use(g, pass, data.picked, graph::access_e::STORAGE_READ);
        }
        use(g, pass, w.lights);
        graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
        graph::use(g, pass, t.gbuffer.normal, graph::access_e::STORAGE_READ);
        // the pick wrote the tiles it left out
        graph::use(g, pass, data.out, pick ? graph::access_e::STORAGE_READ_WRITE : graph::access_e::STORAGE_WRITE);
        if (rays.valid()) { graph::use(g, pass, rays, graph::access_e::STORAGE_READ_WRITE); }
        light_shadows::use(g, pass, w.local_shadows);
        regions::use(g, pass, t);
        frame::use_region_grids(g, pass, t);
        return data.out;
    }

    gpu::LightRefs refs(const graph::graph_t& g, const frame::world_targets_t::lights_t& l)
    {
        gpu::LightRefs r = {};
        if (l.count == 0) { return r; }
        r.lights = graph::address(g, l.records);
        r.shapes = graph::address(g, l.shapes);
        r.grid = graph::address(g, l.grid);
        r.clearance = graph::address(g, l.clearance);
        r.center = l.center;
        r.count = l.count;
        r.flags = l.flags;
        r.untested_rays = l.untested_rays;
        return r;
    }

    gpu::LightRefs steady_refs(const graph::graph_t& g, const frame::world_targets_t::lights_t& l)
    {
        gpu::LightRefs r = refs(g, l);
        if (l.count > 0) { r.lights = graph::address(g, l.steady); }
        return r;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::lights_t& l)
    {
        if (l.count == 0) { return; }
        graph::use(g, pass, l.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.shapes, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.steady, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.grid, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.clearance, graph::access_e::STORAGE_READ);
    }

    u32 slots() { return g_slots; }
} // namespace tau::renderer::light_grid
