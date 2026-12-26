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
            u32 flags = 0;
            u32 view_hash = 0;
        };

        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_clearance;
        u32 g_slots = 0;
        // the light count build_kept's grid was built with
        u32 g_kept_count = 0;
        bool g_slots_reported = false;
        bool g_culling_reported = false;

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& p = *static_cast<const grid_pass_t*>(data);
            const gpu::LightGridParams params = {
                .lights = refs(*rc.graph, p.lights),
                .counters = graph::address(*rc.graph, p.counters),
                .flags = p.flags,
            };
            if (!pipelines::bind(rc, g_grid, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const u32 blocks = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;
            vkCmdDispatch(rc.cmd, blocks, blocks, blocks * TAU_WORLD_GRID_CASCADES);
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

        // l's grid around its centre, no stats
        void add_grid_at(graph::graph_t& g, const frame::world_targets_t& w, const frame::world_targets_t::lights_t& l)
        {
            // the kernel counts into them: nothing reads them back
            const graph::buffer_h counters =
                graph::create_buffer(g, "LightGridAtStats", {TAU_WORLD_GRID_STAT_WORDS * sizeof(u32)});
            const grid_pass_t data = {l, counters, w.lighting->light_grid_culling ? 0u : TAU_LIGHT_GRID_NO_CULLING,
                                      w.main_view};
            const graph::pass_h pass = graph::add_pass(g, "LightGridAt", &record_grid, data);
            graph::use(g, pass, l.records, graph::access_e::STORAGE_READ);
            graph::use(g, pass, l.grid, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, counters, graph::access_e::STORAGE_WRITE);
        }
    } // namespace

    void init()
    {
        g_grid = pipelines::find(GRID_PATH, "cs_light_grid");
        g_clearance = pipelines::find(GRID_PATH, "cs_light_clearance");
    }

    void shutdown()
    {
        g_grid = {};
        g_clearance = {};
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
        graph::pass_h pass =
            graph::add_pass(g, "LightClearance", &record_clearance,
                            clearance_pass_t{w.lights.records, w.lights.clearance, slots, w.main_view});
        graph::use(g, pass, w.lights.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, w.lights.clearance, graph::access_e::STORAGE_WRITE);
        frame::use_tables(g, pass, w);

        const grid_pass_t data = {w.lights, counters, in.light_grid_culling ? 0u : TAU_LIGHT_GRID_NO_CULLING,
                                  w.main_view};
        pass = graph::add_pass(g, "LightGrid", &record_grid, data);
        graph::use(g, pass, w.lights.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, w.lights.grid, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, counters, w.main ? graph::access_e::STORAGE_READ_WRITE : graph::access_e::STORAGE_WRITE);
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

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::lights_t& l)
    {
        if (l.count == 0) { return; }
        graph::use(g, pass, l.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.shapes, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.grid, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.clearance, graph::access_e::STORAGE_READ);
    }

    u32 slots() { return g_slots; }
} // namespace tau::renderer::light_grid
