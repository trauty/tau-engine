#include "light_grid.h"

#include "tau/log.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"

#include <utility>

namespace tau::renderer::light_grid
{
    namespace
    {
        constexpr const char* GRID_PATH = "engine://assets/shaders/light_grid.slang";
        constexpr u64_t GRID_BYTES = u64_t(TAU_WORLD_GRID_CASCADES) * TAU_WORLD_GRID_DIM * TAU_WORLD_GRID_DIM *
                                     TAU_WORLD_GRID_DIM * TAU_LIGHT_GRID_CELL_WORDS * 4;
        constexpr u64_t STAT_BYTES = TAU_LIGHT_GRID_STAT_WORDS * 4;

        struct readback_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            const u32_t* mapped = nullptr;
            bool pending = false;
            u32_t slots = 0;
        };

        struct grid_pass_t
        {
            frame::targets_t::lights_t lights;
            graph::buffer_h counters;
            u32_t view_hash = 0;
        };

        struct stats_pass_t
        {
            graph::buffer_h counters;
            u32_t slot = 0;
        };

        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_clearance;
        readback_t g_readback[MAX_FRAMES_IN_FLIGHT];
        stats_t g_stats;
        bool g_overflow_reported = false;
        bool g_slots_reported = false;

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h counters = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, counters), 0, STAT_BYTES, 0);
        }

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

        void record_stats(const graph::record_ctx_t& rc, const void* data)
        {
            const stats_pass_t& s = *static_cast<const stats_pass_t*>(data);
            const VkBufferCopy region = {0, 0, STAT_BYTES};
            vkCmdCopyBuffer(rc.cmd, graph::buffer(*rc.graph, s.counters), g_readback[s.slot].buffer, 1, &region);
        }

        // the completed frame that used this slot last
        void collect(u32_t slot)
        {
            readback_t& r = g_readback[slot];
            if (!r.pending) { return; }
            r.pending = false;
            g_stats = {
                .valid = true,
                .slots = r.slots,
                .overflow_cells = r.mapped[TAU_LIGHT_GRID_STAT_OVERFLOW],
                .most_in_cell = r.mapped[TAU_LIGHT_GRID_STAT_MAX],
            };
            if (g_stats.overflow_cells > 0 && !std::exchange(g_overflow_reported, true))
            {
                TAU_LOG_WARN("RENDERER",
                             "Light grid: {} cells touched by more than {} lights (up to {}), the higher slots are not "
                             "lit there (debug view: light grid)",
                             g_stats.overflow_cells, TAU_LIGHT_GRID_MAX_PER_CELL, g_stats.most_in_cell);
            }
        }
    } // namespace

    void init()
    {
        g_grid = pipelines::find(GRID_PATH, "cs_light_grid");
        g_clearance = pipelines::find(GRID_PATH, "cs_light_clearance");
        for (readback_t& r : g_readback)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = STAT_BYTES,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };
            VmaAllocationInfo out;
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &r.buffer, &r.allocation, &out));
            device::name_allocation(r.allocation, "readback: light grid stats");
            r.mapped = static_cast<const u32_t*>(out.pMappedData);
        }
    }

    void shutdown()
    {
        for (readback_t& r : g_readback)
        {
            if (r.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, r.buffer, r.allocation); }
            r = {};
        }
        g_grid = {};
        g_clearance = {};
        g_stats = {};
    }

    void build(graph::graph_t& g, frame::targets_t& t, const render_scene_t* scene, const vec3& center, u32_t view_hash)
    {
        collect(g.frame_slot);
        t.lights = {};
        const lighting_settings_t& set = settings::get().lighting;
        u32_t slots = scene && set.local_lights ? scene::light_slots(*scene) : 0u;
        if (slots == 0)
        {
            g_stats = {};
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
        }

        t.lights.records = scene::lights(*scene);
        t.lights.shapes = scene::light_shapes(*scene);
        t.lights.grid = graph::create_buffer(g, "LightGrid", {GRID_BYTES});
        t.lights.center = center;
        t.lights.count = slots;
        t.lights.flags = (set.brute_force_lights ? TAU_LIGHT_REFS_BRUTE_FORCE : 0u) |
                         (scene::area_lights(*scene) > 0 ? TAU_LIGHT_REFS_AREA : 0u);

        const graph::buffer_h counters = graph::create_buffer(g, "LightGridCounters", {STAT_BYTES});
        const graph::pass_h clear = graph::add_pass(g, "LightGridClear", &record_clear, counters);
        graph::use(g, clear, counters, graph::access_e::TRANSFER_DST);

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

        readback_t& r = g_readback[g.frame_slot];
        r.pending = true;
        r.slots = slots;
        const stats_pass_t stats_data = {counters, g.frame_slot};
        const graph::pass_h stats_pass =
            graph::add_pass(g, "LightGridStats", &record_stats, stats_data, graph::PASS_SIDE_EFFECT);
        graph::use(g, stats_pass, counters, graph::access_e::TRANSFER_SRC);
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

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::light_grid
