#include "decals.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/components/decal.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/scene.h"
#include "tau/render/table.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tau::renderer::decals
{
    namespace
    {
        constexpr const char* GRID_PATH = "engine://assets/shaders/decal_grid.slang";
        // the grid names decals by u16
        constexpr u32_t MAX_DECALS = 0xFFFF;
        constexpr u64_t GRID_BYTES = u64_t(TAU_WORLD_GRID_CASCADES) * TAU_WORLD_GRID_DIM * TAU_WORLD_GRID_DIM *
                                     TAU_WORLD_GRID_DIM * TAU_DECAL_GRID_CELL_WORDS * 4;

        pipelines::pipeline_h g_grid;

        struct entry_t
        {
            i32_t layer = 0;
            u32_t order = 0;
            gpu::DecalRecord record;
            vec4 lo;
            vec4 hi;
        };
        std::vector<entry_t> g_entries;

        struct grid_pass_t
        {
            view_t view;
            u32_t view_hash = 0;
        };

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& p = *static_cast<const grid_pass_t*>(data);
            const gpu::DecalRefs r = refs(*rc.graph, p.view);
            if (!pipelines::bind(rc.cmd, g_grid, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&r, sizeof(r)), 0, 0, 0});
            const u32_t blocks = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;
            vkCmdDispatch(rc.cmd, blocks, blocks, blocks * TAU_WORLD_GRID_CASCADES);
        }

        // the record of a decal with box `world`; false: nothing to paint with
        bool make_entry(const decal_t& d, const mat4& world, entry_t& out)
        {
            const material_t* m = assets::get(d.material);
            if (!m || m->row == ~0u) { return false; }
            if (m->domain != material_domain_e::DECAL)
            {
                static std::unordered_set<u64_t> warned;
                if (warned.insert(d.material.guid()).second)
                {
                    TAU_LOG_WARN("DECALS", "{} has no decal class: decals cannot paint with it",
                                 assets::path_of(d.material.handle));
                }
                return false;
            }

            // the unit cube +-0.5 to [0, 1]^3
            const mat4 inv = inverse(world);
            gpu::DecalRecord& r = out.record;
            r = {};
            for (int row = 0; row < 3; row++)
            {
                r.to_decal[row] = {inv[0][row], inv[1][row], inv[2][row], inv[3][row] + 0.5f};
            }
            r.opacity = d.opacity;
            r.angle_fade = std::clamp(d.angle_fade, -1.0f, 0.999f);
            r.end_fade = std::max(d.end_fade, 1.0f);
            r.flags = static_cast<u32_t>(d.receive) + 1u;
            r.material = m->row;

            // the oriented box's world box (Arvo)
            vec3 e = {};
            for (int axis = 0; axis < 3; axis++)
            {
                e.x += std::abs(world[axis][0]) * 0.5f;
                e.y += std::abs(world[axis][1]) * 0.5f;
                e.z += std::abs(world[axis][2]) * 0.5f;
            }
            const vec3 c = {world[3][0], world[3][1], world[3][2]};
            out.lo = {c.x - e.x, c.y - e.y, c.z - e.z, 0.0f};
            out.hi = {c.x + e.x, c.y + e.y, c.z + e.z, 0.0f};
            return true;
        }
    } // namespace

    void init() { g_grid = pipelines::find(GRID_PATH, "cs_decal_grid"); }

    void shutdown()
    {
        g_grid = {};
        g_entries = {};
    }

    void sync(render_scene_t& s, ecs::registry_t& reg)
    {
        ZoneScopedN("Decals");
        g_entries.clear();
        auto& pool = reg.storage<decal_t>();
        for (auto [e, d] : pool.each())
        {
            if (!reg.all_of<transform_t>(e)) { continue; }
            entry_t entry;
            if (!make_entry(d, transform_system::world_matrix(reg, e), entry)) { continue; }
            entry.layer = d.layer;
            entry.order = static_cast<u32_t>(pool.index(e));

            // a direct child of a mesh renderer paints only it (nothing until its slots exist)
            const ecs::entity_t parent = reg.get<transform_t>(e).get_parent();
            if (parent != ecs::NULL_ENTITY && reg.valid(parent) && reg.all_of<mesh_renderer_t>(parent))
            {
                const scene::renderer_info_t info = scene::renderer_info(s, parent);
                entry.record.flags |= TAU_DECAL_ATTACHED;
                entry.record.parent_first = info.found && info.first != table::NO_SLOT ? info.first : 0u;
                entry.record.parent_count = info.found && info.first != table::NO_SLOT ? info.count : 0u;
            }
            g_entries.push_back(entry);
        }
        std::sort(g_entries.begin(), g_entries.end(), [](const entry_t& a, const entry_t& b)
                  { return a.layer != b.layer ? a.layer < b.layer : a.order < b.order; });
        if (g_entries.size() > MAX_DECALS)
        {
            static bool warned = false;
            if (!std::exchange(warned, true))
            {
                TAU_LOG_WARN("DECALS", "{} decals, the grid names at most {}: the rest are not drawn", g_entries.size(),
                             MAX_DECALS);
            }
            g_entries.resize(MAX_DECALS);
        }

        // rewritten only when something changed
        const u32_t n = static_cast<u32_t>(g_entries.size());
        bool same = n == s.decal_count;
        for (u32_t i = 0; same && i < n; i++)
        {
            same = std::memcmp(&g_entries[i].record, &s.decal_rows[i], sizeof(gpu::DecalRecord)) == 0 &&
                   std::memcmp(&g_entries[i].lo, &s.decal_bounds[2 * i], sizeof(vec4)) == 0 &&
                   std::memcmp(&g_entries[i].hi, &s.decal_bounds[2 * i + 1], sizeof(vec4)) == 0;
        }
        if (same) { return; }

        if (n > s.decal_reserved)
        {
            if (s.decal_first != table::NO_SLOT) { table::release(s.decals, s.decal_first, s.decal_reserved); }
            s.decal_reserved = std::max(n, s.decal_reserved * 2);
            s.decal_first = table::alloc(s.decals, s.decal_reserved);
        }
        s.decal_count = n;
        s.decal_rows.resize(n);
        s.decal_bounds.resize(2 * size_t(n));
        auto lock = table::lock(s.decals);
        for (u32_t i = 0; i < n; i++)
        {
            const entry_t& entry = g_entries[i];
            s.decal_rows[i] = entry.record;
            s.decal_bounds[2 * i] = entry.lo;
            s.decal_bounds[2 * i + 1] = entry.hi;
            std::memcpy(table::row(s.decals, 0, s.decal_first + i), &entry.record, sizeof(entry.record));
            std::memcpy(table::row(s.decals, 1, s.decal_first + i), &s.decal_bounds[2 * i], 2 * sizeof(vec4));
            table::mark_dirty(s.decals, s.decal_first + i);
        }
    }

    view_t build(graph::graph_t& g, const render_scene_t& s, u32_t view_hash)
    {
        view_t v;
        if (s.decal_count == 0 || s.decal_first == table::NO_SLOT) { return v; }
        v.records = scene::decal_records(s);
        v.bounds = scene::decal_bounds(s);
        v.first = s.decal_first;
        v.count = s.decal_count;
        v.grid = graph::create_buffer(g, "DecalGrid", {GRID_BYTES});

        const grid_pass_t data = {v, view_hash};
        const graph::pass_h pass = graph::add_pass(g, "DecalGrid", &record_grid, data);
        graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.bounds, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.grid, graph::access_e::STORAGE_WRITE);
        return v;
    }

    gpu::DecalRefs refs(const graph::graph_t& g, const view_t& v)
    {
        gpu::DecalRefs r = {};
        if (v.count == 0) { return r; }
        r.decals = graph::address(g, v.records) + u64_t(v.first) * sizeof(gpu::DecalRecord);
        r.bounds = graph::address(g, v.bounds) + u64_t(v.first) * 2 * sizeof(vec4);
        r.grid = graph::address(g, v.grid);
        r.count = v.count;
        return r;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const view_t& v)
    {
        if (v.count == 0) { return; }
        graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.bounds, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.grid, graph::access_e::STORAGE_READ);
    }
} // namespace tau::renderer::decals
