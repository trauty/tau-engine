#include "light_grid.h"

#include "tau/log.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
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
            frame::targets_t::lights_t lights;
            graph::buffer_h counters;
            u32_t view_hash = 0;
        };

        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_clearance;
        u32_t g_slots = 0;
        bool g_slots_reported = false;

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& p = *static_cast<const grid_pass_t*>(data);
            const gpu::LightGridParams params = {
                .lights = refs(*rc.graph, p.lights),
                .counters = graph::address(*rc.graph, p.counters),
            };
            if (!pipelines::bind(rc.cmd, g_grid, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const u32_t blocks = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;
            vkCmdDispatch(rc.cmd, blocks, blocks, blocks * TAU_WORLD_GRID_CASCADES);
        }

        struct clearance_pass_t
        {
            graph::buffer_h lights;
            graph::buffer_h out;
            u32_t count = 0;
            u32_t view_hash = 0;
        };

        void record_clearance(const graph::record_ctx_t& rc, const void* data)
        {
            const clearance_pass_t& c = *static_cast<const clearance_pass_t*>(data);
            const gpu::LightClearanceParams params = {
                .lights = graph::address(*rc.graph, c.lights),
                .out = graph::address(*rc.graph, c.out),
                .count = c.count,
            };
            if (!pipelines::bind(rc.cmd, g_clearance, frame::view_globals_offset(c.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, c.count, 1, 1);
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

    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center, u32_t view_hash)
    {
        t.lights = {};
        const lighting_settings_t& set = settings::get().lighting;
        u32_t slots = scene && set.local_lights ? scene::light_slots(*scene) : 0u;
        g_slots = slots;
        if (slots == 0)
        {
            world_grid::skip_stats(world_grid::grid_e::LIGHTS);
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
            g_slots = slots;
        }

        t.lights.records = scene::lights(*scene);
        t.lights.shapes = scene::light_shapes(*scene);
        t.lights.grid = graph::create_buffer(g, "LightGrid", {world_grid::bytes(TAU_LIGHT_GRID_CELL_WORDS)});
        t.lights.center = center;
        t.lights.count = slots;
        t.lights.flags = (set.brute_force_lights ? TAU_LIGHT_REFS_BRUTE_FORCE : 0u) |
                         (scene::area_lights(*scene) > 0 ? TAU_LIGHT_REFS_AREA : 0u);

        const graph::buffer_h counters = world_grid::begin_stats(g, world_grid::grid_e::LIGHTS);

        // each light's distance to the nearest geometry, this frame's TLAS
        t.lights.clearance = graph::create_buffer(g, "LightClearance", {u64_t(slots) * 4});
        graph::pass_h pass = graph::add_pass(g, "LightClearance", &record_clearance,
                                             clearance_pass_t{t.lights.records, t.lights.clearance, slots, view_hash});
        graph::use(g, pass, t.lights.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.lights.clearance, graph::access_e::STORAGE_WRITE);
        frame::use_tables(g, pass, t);

        const grid_pass_t data = {t.lights, counters, view_hash};
        pass = graph::add_pass(g, "LightGrid", &record_grid, data);
        graph::use(g, pass, t.lights.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.lights.grid, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, counters, graph::access_e::STORAGE_READ_WRITE);
        world_grid::end_stats(g, world_grid::grid_e::LIGHTS, counters);
    }

    gpu::LightRefs refs(const graph::graph_t& g, const frame::targets_t::lights_t& l)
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
        return r;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t::lights_t& l)
    {
        if (l.count == 0) { return; }
        graph::use(g, pass, l.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.shapes, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.grid, graph::access_e::STORAGE_READ);
        graph::use(g, pass, l.clearance, graph::access_e::STORAGE_READ);
    }

    u32_t slots() { return g_slots; }
} // namespace tau::renderer::light_grid
