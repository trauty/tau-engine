#include "decals.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/texture.h"
#include "tau/components/decal.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/table.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <array>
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
        constexpr u32 MAX_DECALS = 0xFFFF;

        pipelines::pipeline_h g_grid;

        struct entry_t
        {
            i32 layer = 0;
            // ties in a layer: the guid (an entity without one after every guid, by its id)
            u64 order = 0;
            gpu::DecalRecord record;
            vec4 lo;
            vec4 hi;
            bool lit = false;
            scene::decal_light_desc_t light;
        };
        // the decal count build_kept's grid was built with
        u32 g_kept_count = 0;
        std::vector<entry_t> g_entries;
        std::vector<scene::decal_light_desc_t> g_lights;

        // the auto range: where the face-on intensity/d^2 falls to this (lux)
        constexpr f32 DECAL_LIGHT_CUT = 81.92f;

        // an emissive decal's rect light on its box's +Z face, 2 cm out (no self-shadowing), diffuse only where
        // traced reflections show the glow. False: it emits nothing
        bool make_light(const decal_t& d, const material_t& m, const mat4& world, scene::decal_light_desc_t& out)
        {
            vec3 emission = {};
            f32 nits = 0.0f;
            vec4 weights = {};
            vec4 color = {1.0f, 1.0f, 1.0f, 1.0f};
            if (!m.get("emission"_h, emission) || !m.get("emission_nits"_h, nits) || !m.get("weights"_h, weights))
            {
                return false;
            }
            m.get("color"_h, color);
            const vec3 e = emission * nits;
            if (weights.w <= 0.0f || dot(e, e) <= 0.0f) { return false; }
            vec3 tex_mean = {1.0f, 1.0f, 1.0f};
            if (const asset_t<texture_t>* tex = m.textures.find("emission_tex"_h))
            {
                if (const texture_t* t = assets::get(*tex)) { tex_mean = t->mean; }
            }

            // the unit cube: half axes are half the columns
            const vec3 ax = world[0].xyz() * 0.5f;
            const vec3 ay = world[1].xyz() * 0.5f;
            const vec3 az = world[2].xyz() * 0.5f;
            const f32 hh = length(ay);
            const vec3 n = normalize(az);
            // the box's average radiance
            const vec3 radiance = e * tex_mean * (d.opacity * color.w * weights.w);
            const f32 area = 4.0f * length(ax) * hh;
            if (!(area > 0.0f) || !(std::max(radiance.x, std::max(radiance.y, radiance.z)) > 0.0f)) { return false; }

            gpu::Light& l = out.light;
            l = {};
            l.position = translation_of(world) + n * 0.02f;
            l.direction = n;
            l.flags = TAU_LIGHT_RECT | TAU_LIGHT_DIFFUSE_ONLY;
            // face-on intensity = radiance x area
            l.color = radiance * area;
            l.spot_scale = area;
            l.radius = std::sqrt(area / 3.14159265358979f);
            l.shadow_tile = TAU_LIGHT_SHADOW_NONE;
            l.shadow_fade = 1.0f;
            const f32 peak = std::max(l.color.x, std::max(l.color.y, l.color.z));
            l.range = d.light_range > 0.0f ? d.light_range : std::clamp(std::sqrt(peak / DECAL_LIGHT_CUT), 2.0f, 64.0f);
            out.shape = {};
            out.shape.axis = ax - n * dot(ax, n);
            out.shape.half_height = hh;
            return true;
        }

        struct grid_pass_t
        {
            view_t view;
            graph::buffer_h counters;
            u32 view_hash = 0;
        };

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& p = *static_cast<const grid_pass_t*>(data);
            const gpu::DecalGridParams params = {
                .decals = refs(*rc.graph, p.view),
                .bounds = graph::address(*rc.graph, p.view.bounds) + u64(p.view.first) * 2 * sizeof(vec4),
                .counters = graph::address(*rc.graph, p.counters),
            };
            if (!pipelines::bind(rc, g_grid, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            const u32 blocks = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;
            vkCmdDispatch(rc.cmd, blocks, blocks, blocks * TAU_WORLD_GRID_CASCADES);
        }

        // the record of a decal with box `world`; false: nothing to paint with
        bool make_entry(const decal_t& d, const mat4& world, entry_t& out)
        {
            const material_t* m = assets::get(d.material);
            if (!m || m->row == ~0u) { return false; }
            if (m->domain != material_domain_e::DECAL)
            {
                static std::unordered_set<u64> warned;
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
            for (i32 row = 0; row < 3; row++)
            {
                r.to_decal[row] = {inv[0][row], inv[1][row], inv[2][row], inv[3][row] + 0.5f};
            }
            r.opacity = d.opacity;
            r.angle_fade = std::clamp(d.angle_fade, -1.0f, 0.999f);
            r.end_fade = std::max(d.end_fade, 1.0f);
            r.flags = static_cast<u32>(d.receive) + 1u;
            r.material = m->row;

            // the oriented box's world box (Arvo)
            vec3 e = {};
            for (i32 axis = 0; axis < 3; axis++)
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
        g_lights = {};
    }

    void sync(render_scene_t& s, ecs::registry_t& reg)
    {
        ZoneScopedN("Decals");
        g_entries.clear();
        g_lights.clear();
        const bool lights = settings::debug().lighting.decal_lights;
        auto& pool = reg.storage<decal_t>();
        for (auto [e, d] : pool.each())
        {
            if (!reg.all_of<transform_t>(e)) { continue; }
            entry_t entry;
            const mat4 world = transform_system::shown_world_matrix(reg, e);
            if (!make_entry(d, world, entry)) { continue; }
            entry.layer = d.layer;
            const u64 guid = guid_system::of(reg, e);
            entry.order = guid != 0 ? guid : (u64(static_cast<u32>(e)) | (1ull << 63));

            // a direct child of a mesh renderer paints only it (nothing until its slots exist)
            const ecs::entity_t parent = transform_system::parent(reg, e);
            const bool attached =
                parent != ecs::NULL_ENTITY && reg.valid(parent) && reg.all_of<mesh_renderer_t>(parent);
            if (attached)
            {
                const scene::renderer_info_t info = scene::renderer_info(s, parent);
                entry.record.flags |= TAU_DECAL_ATTACHED;
                entry.record.parent_first = info.found && info.first != table::NO_SLOT ? info.first : 0u;
                entry.record.parent_count = info.found && info.first != table::NO_SLOT ? info.count : 0u;
            }
            // attached decals: not a light (it would have to follow the mesh's instances)
            else if (lights && d.emits_light)
            {
                if (make_light(d, *assets::get(d.material), world, entry.light))
                {
                    entry.light.key = entry.order;
                    entry.record.flags |= TAU_DECAL_LIGHT;
                    entry.lit = true;
                }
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
                TAU_LOG_WARN("DECALS", "{} decals, the grid names at most {}: the lowest layers are not drawn",
                             g_entries.size(), MAX_DECALS);
            }
            g_entries.erase(g_entries.begin(), g_entries.end() - MAX_DECALS);
        }

        // slots in draw order
        for (const entry_t& entry : g_entries)
        {
            if (entry.lit) { g_lights.push_back(entry.light); }
        }
        scene::sync_decal_lights(s, g_lights);

        // rewritten only when something changed
        const u32 n = static_cast<u32>(g_entries.size());
        bool same = n == s.decal_count;
        for (u32 i = 0; same && i < n; i++)
        {
            same = std::memcmp(&g_entries[i].record, &s.decal_rows[i], sizeof(gpu::DecalRecord)) == 0 &&
                   std::memcmp(&g_entries[i].lo, &s.decal_bounds[2 * i], sizeof(vec4)) == 0 &&
                   std::memcmp(&g_entries[i].hi, &s.decal_bounds[2 * i + 1], sizeof(vec4)) == 0;
        }
        if (same) { return; }

        // the GI: the decals that came, went or changed (matched by content: a shifted draw order is no change)
        const auto key = [](const gpu::DecalRecord& record, const vec4& lo, const vec4& hi)
        {
            u64 h = 14695981039346656037ull;
            for (const auto& [data, size] : {
                     std::pair<const void*, size_t>{&record, sizeof(record)},
                     std::pair<const void*, size_t>{&lo,     sizeof(vec3)  },
                     std::pair<const void*, size_t>{&hi,     sizeof(vec3)  }
            })
            {
                const u8* bytes = static_cast<const u8*>(data);
                for (size_t i = 0; i < size; i++) { h = (h ^ bytes[i]) * 1099511628211ull; }
            }
            return h;
        };
        std::unordered_set<u64> old_keys;
        std::unordered_set<u64> new_keys;
        for (u32 i = 0; i < s.decal_count; i++)
        {
            old_keys.insert(key(s.decal_rows[i], s.decal_bounds[2 * i], s.decal_bounds[2 * i + 1]));
        }
        for (const entry_t& entry : g_entries)
        {
            const u64 k = key(entry.record, entry.lo, entry.hi);
            new_keys.insert(k);
            if (!old_keys.contains(k)) { s.gi_changes.push_back({entry.lo.xyz(), entry.hi.xyz()}); }
        }
        for (u32 i = 0; i < s.decal_count; i++)
        {
            if (!new_keys.contains(key(s.decal_rows[i], s.decal_bounds[2 * i], s.decal_bounds[2 * i + 1])))
            {
                s.gi_changes.push_back({s.decal_bounds[2 * i].xyz(), s.decal_bounds[2 * i + 1].xyz()});
            }
        }

        if (n > s.decal_reserved)
        {
            if (s.decal_first != table::NO_SLOT) { table::release(s.decals, s.decal_first, s.decal_reserved); }
            s.decal_reserved = std::max(n, s.decal_reserved * 2);
            s.decal_first = table::alloc(s.decals, s.decal_reserved);
        }
        s.decal_count = n;
        s.decal_rows.resize(n);
        s.decal_bounds.resize(2 * size_t(n));
        const auto rows = table::lock(s.decals);
        for (u32 i = 0; i < n; i++)
        {
            const entry_t& entry = g_entries[i];
            s.decal_rows[i] = entry.record;
            s.decal_bounds[2 * i] = entry.lo;
            s.decal_bounds[2 * i + 1] = entry.hi;
            *rows.row<gpu::DecalRecord>(0, s.decal_first + i) = entry.record;
            *rows.row<std::array<vec4, 2>>(1, s.decal_first + i) = {entry.lo, entry.hi};
            rows.mark_dirty(s.decal_first + i);
        }
    }

    // v's grid around its centre, no stats
    static void add_grid_at(graph::graph_t& g, const view_t& v, u32 view_hash)
    {
        // the kernel counts into them: nothing reads them back
        const graph::buffer_h counters =
            graph::create_buffer(g, "DecalGridAtStats", {TAU_WORLD_GRID_STAT_WORDS * sizeof(u32)});
        const grid_pass_t data = {v, counters, view_hash};
        const graph::pass_h pass = graph::add_pass(g, "DecalGridAt", &record_grid, data);
        graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.bounds, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.grid, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, counters, graph::access_e::STORAGE_WRITE);
    }

    view_t build(graph::graph_t& g, const render_scene_t& s, u32 view_hash, const vec3& center)
    {
        view_t v;
        if (s.decal_count == 0 || s.decal_first == table::NO_SLOT)
        {
            world_grid::skip_stats(world_grid::grid_e::DECALS);
            return v;
        }
        v.records = scene::decal_records(s);
        v.bounds = scene::decal_bounds(s);
        v.first = s.decal_first;
        v.count = s.decal_count;
        v.center = center;
        v.grid = graph::create_buffer(g, "DecalGrid", {world_grid::bytes(TAU_DECAL_GRID_CELL_WORDS)});

        const graph::buffer_h counters = world_grid::begin_stats(g, world_grid::grid_e::DECALS);
        const grid_pass_t data = {v, counters, view_hash};
        const graph::pass_h pass = graph::add_pass(g, "DecalGrid", &record_grid, data);
        graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.bounds, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.grid, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, counters, graph::access_e::STORAGE_READ_WRITE);
        world_grid::end_stats(g, world_grid::grid_e::DECALS, counters);
        return v;
    }

    view_t build_at(graph::graph_t& g, const view_t& view, u32 view_hash, const vec3& center)
    {
        if (view.count == 0) { return view; }
        view_t v = view;
        v.center = center;
        v.grid = graph::create_buffer(g, "DecalGridAt", {world_grid::bytes(TAU_DECAL_GRID_CELL_WORDS)});
        add_grid_at(g, v, view_hash);
        return v;
    }

    view_t build_kept(graph::graph_t& g, const view_t& view, u32 view_hash, const vec3& center, bool start)
    {
        if (view.count == 0) { return view; }
        view_t v = view;
        v.center = center;
        v.grid = graph::persistent_buffer(g, "DecalGridKept", {world_grid::bytes(TAU_DECAL_GRID_CELL_WORDS)});
        if (start || graph::restarted(g, v.grid) || v.count != g_kept_count) { add_grid_at(g, v, view_hash); }
        g_kept_count = v.count;
        return v;
    }

    void build_regions(graph::graph_t& g, const view_t& view, frame::view_targets_t& t)
    {
        if (view.count == 0) { return; }
        for (const regions::region_t& r : regions::list())
        {
            if (!r.grids || r.id > TAU_REGIONS_MAX) { continue; }
            t.region_grids[r.id - 1].decals = build_at(g, view, r.view_hash, r.view.position).grid;
        }
    }

    view_t of_region(const view_t& view, const frame::view_targets_t& t, u32 region)
    {
        if (region == 0 || region > TAU_REGIONS_MAX || !t.region_grids[region - 1].decals.valid()) { return view; }
        view_t v = view;
        v.grid = t.region_grids[region - 1].decals;
        v.center = t.region_grids[region - 1].center;
        return v;
    }

    gpu::DecalRefs refs(const graph::graph_t& g, const view_t& v)
    {
        gpu::DecalRefs r = {};
        if (v.count == 0) { return r; }
        r.decals = graph::address(g, v.records) + u64(v.first) * sizeof(gpu::DecalRecord);
        r.grid = graph::address(g, v.grid);
        r.center = v.center;
        r.count = v.count;
        return r;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const view_t& v)
    {
        if (v.count == 0) { return; }
        graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
        graph::use(g, pass, v.grid, graph::access_e::STORAGE_READ);
    }
} // namespace tau::renderer::decals
