#include "stress.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/components/light.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/render/scene.h"
#include "tau/rhi/device.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace tau::runner::stress
{
    namespace
    {
        // m, larger scene meshes are copied scaled down to it
        constexpr f32 MAX_SOURCE_SIZE = 3.0f;
        constexpr f32 REMOVAL_PERIOD = 5.0f;
        constexpr f32 REMOVAL_GAP = 1.0f;
        // runtime meshes and lights: one every period, the light moved halfway, both gone after the lifetime
        constexpr f32 CYCLE_PERIOD = 2.0f;
        constexpr f32 CYCLE_LIFETIME = 6.0f;
        constexpr u32_t CYCLE_SLOTS = 4;
        constexpr u32_t MESH_INSTANCES = 3;
        // each minute the mesh cycle pauses for its last QUIET seconds: no runtime mesh live, the memory sampled
        constexpr f32 MINUTE = 60.0f;
        constexpr f32 QUIET = 10.0f;
        // quiet samples the memory check needs after the run settled
        constexpr u32_t MIN_QUIET = 3;
        constexpr u64_t MB = 1ull << 20;
        constexpr f32 TWO_PI = 6.2831853f;

        struct source_t
        {
            asset_t<mesh_t> mesh;
            std::vector<asset_t<material_t>> materials;
            vec3 scale;
        };

        // a load-time entity taken out, and how it comes back
        struct removed_t
        {
            bool active = false;
            u64_t guid = 0;
            u64_t parent = 0;
            vec3 position;
            quat rotation;
            vec3 scale;
            mesh_renderer_t renderer;
            f32 back_at = 0.0f;
        };

        struct runtime_mesh_t
        {
            bool live = false;
            bool resolved = false;
            f32 born = 0.0f;
            asset_t<mesh_t> mesh;
            ecs::entity_t entities[MESH_INSTANCES] = {};
        };

        struct runtime_light_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            f32 born = 0.0f;
            bool moved = false;
        };

        struct mover_t
        {
            ecs::entity_t entity;
            vec3 base;
            f32 phase;
            f32 speed;
        };

        config_t g_config;
        u32_t g_rng = 0x9E3779B9u;
        f32 g_clock = 0.0f;
        f32 g_owed = 0.0f;
        u32_t g_events = 0;
        vec3 g_lo;
        vec3 g_hi;

        std::vector<source_t> g_sources;
        std::vector<asset_t<material_t>> g_materials;
        std::vector<u64_t> g_candidates;
        std::deque<ecs::entity_t> g_live;

        removed_t g_removed;
        f32 g_next_removal = 2.0f;
        u32_t g_removals = 0;
        // a same-frame return keeps its slots: checked the frame after
        u64_t g_slot_check_guid = 0;
        u32_t g_slot_check_first = 0;
        u32_t g_slot_checks = 0;
        u32_t g_slot_failures = 0;

        std::vector<std::string> g_mesh_paths;
        u32_t g_next_path = 0;
        runtime_mesh_t g_meshes[CYCLE_SLOTS];
        runtime_light_t g_lights[CYCLE_SLOTS];
        f32 g_next_cycle = 1.0f;
        u32_t g_meshes_made = 0;
        u32_t g_meshes_freed = 0;
        u32_t g_meshes_unresolved = 0;
        u32_t g_collects_in_flight = 0;
        u32_t g_lights_made = 0;

        std::vector<u64_t> g_memory;
        // memory with no runtime mesh live, and when
        std::vector<std::pair<f32, u64_t>> g_quiet;
        u32_t g_quiet_minute = 0;
        // every runtime mesh path loaded once: the high-water marks (build scratch) are reached
        f32 g_full_pass_at = -1.0f;
        std::vector<u32_t> g_growths;

        std::vector<mover_t> g_movers;
        f32 g_mover_clock = 0.0f;
        // --animate-lights: each local light around where it started
        std::vector<mover_t> g_light_movers;
        // --dir-light-turn: each directional light's rotation at the start
        std::vector<std::pair<ecs::entity_t, quat>> g_turned;

        u32_t rand_u32()
        {
            g_rng = g_rng * 1664525u + 1013904223u;
            return g_rng >> 8;
        }

        f32 unit() { return static_cast<f32>(rand_u32() & 0xFFFFu) / 65535.0f; }

        vec3 random_position(f32 y_min, f32 y_span)
        { return g_lo + (g_hi - g_lo) * vec3{unit(), y_min + unit() * y_span, unit()}; }

        std::string fmt_seconds(f32 s) { return "settled at " + std::to_string(static_cast<u32_t>(s)) + " s"; }

        f32 max_abs(vec3 v) { return std::max({std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)}); }

        u32_t table_growths(const world_t& world)
        {
            const renderer::render_scene_t* s = renderer::scene::of(world);
            return s ? s->instances.growths + s->lights.growths : 0;
        }

        ecs::entity_t make_entity(world_t& world, vec3 position, quat rotation, vec3 scale, u64_t guid = 0)
        {
            ecs::registry_t& reg = world.registry;
            const ecs::entity_t e = reg.create();
            if (guid != 0) { guid_system::assign(reg, e, guid); }
            else
            {
                guid_system::ensure(reg, e);
            }
            transform_t& t = reg.emplace<transform_t>(e);
            t.local_position = position;
            t.local_rotation = rotation;
            t.local_scale = scale;
            return e;
        }

        bool resolved(const world_t& world, ecs::entity_t e)
        {
            if (!renderer::scene::of(world)) { return false; }
            const renderer::scene::renderer_info_t r = renderer::scene::renderer_info(*renderer::scene::of(world), e);
            return r.found && r.count > 0 && !r.pending;
        }

        void gather(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            bool any = false;
            for (auto [e, mr, t] : reg.view<mesh_renderer_t, transform_t>().each())
            {
                const mesh_t* mesh = assets::get(mr.mesh);
                if (!mesh) { continue; }

                const vec3 scale = transform_system::get_world_scale(reg, e);
                const vec3 c = transform_point(transform_system::world_matrix(reg, e), mesh->local_center);
                g_lo = any ? vec3{std::min(g_lo.x, c.x), std::min(g_lo.y, c.y), std::min(g_lo.z, c.z)} : c;
                g_hi = any ? vec3{std::max(g_hi.x, c.x), std::max(g_hi.y, c.y), std::max(g_hi.z, c.z)} : c;
                any = true;

                for (u32_t i = 0; i < mesh->submeshes.size(); i++)
                {
                    const asset_t<material_t> m = slot_material(mr, mesh, i);
                    if (m.is_valid() && std::none_of(g_materials.begin(), g_materials.end(),
                                                     [&](const asset_t<material_t>& o) { return o == m; }))
                    {
                        g_materials.push_back(assets::pin(m));
                    }
                }
                const f32 size = mesh->local_radius * max_abs(scale) * 2.0f;
                if (size > 0.0f)
                {
                    g_sources.push_back(
                        {assets::pin(mr.mesh), mr.materials, scale * std::min(1.0f, MAX_SOURCE_SIZE / size)});
                }
                if (transform_system::first_child(reg, e) == ecs::NULL_ENTITY)
                {
                    g_candidates.push_back(guid_system::ensure(reg, e));
                }
            }
            // a flat scene still gets some height to spawn into
            g_hi.y = std::max(g_hi.y, g_lo.y + 2.0f);

            // meshes the scene does not use: the runtime mesh cycle loads and unloads them
            for (const auto& [path, guid] : assets::locations("game://"))
            {
                if (!assets::path_is(path, get_type_id<mesh_t>())) { continue; }
                const asset_handle_t h = assets::find(path);
                if (!h.is_valid() || assets::state(h) != asset_state_e::READY) { g_mesh_paths.push_back(path); }
            }
            std::sort(g_mesh_paths.begin(), g_mesh_paths.end());
        }

        void spawn(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            if (g_live.size() >= g_config.churn)
            {
                if (reg.valid(g_live.front())) { reg.destroy(g_live.front()); }
                g_live.pop_front();
            }

            const source_t& src = g_sources[rand_u32() % g_sources.size()];
            const ecs::entity_t e = make_entity(world, random_position(0.0f, 0.5f),
                                                angle_axis(unit() * TWO_PI, vec3{0.0f, 1.0f, 0.0f}), src.scale);
            reg.emplace<mesh_renderer_t>(e, mesh_renderer_t{src.mesh, src.materials});
            g_live.push_back(e);

            if (g_events % 7 == 0 && g_live.size() > 1 && !g_materials.empty())
            {
                const ecs::entity_t target = g_live[rand_u32() % g_live.size()];
                if (reg.valid(target))
                {
                    mesh_renderer_t& mr = reg.get<mesh_renderer_t>(target);
                    const mesh_t* mesh = assets::get(mr.mesh);
                    mr.materials.assign(mesh ? mesh->submeshes.size() : 1,
                                        g_materials[rand_u32() % g_materials.size()]);
                }
            }
        }

        void bring_back(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            const ecs::entity_t e =
                make_entity(world, g_removed.position, g_removed.rotation, g_removed.scale, g_removed.guid);
            const ecs::entity_t parent = g_removed.parent ? guid_system::find(reg, g_removed.parent) : ecs::NULL_ENTITY;
            if (parent != ecs::NULL_ENTITY) { transform_system::set_parent(reg, e, parent); }
            reg.emplace<mesh_renderer_t>(e, g_removed.renderer);
            assets::unpin(g_removed.renderer.mesh.handle);
            for (const asset_t<material_t>& m : g_removed.renderer.materials) { assets::unpin(m.handle); }
            g_removed.active = false;
        }

        void removals(world_t& world)
        {
            ecs::registry_t& reg = world.registry;

            if (g_slot_check_guid != 0)
            {
                const ecs::entity_t e = guid_system::find(reg, g_slot_check_guid);
                const renderer::scene::renderer_info_t r =
                    renderer::scene::renderer_info(*renderer::scene::of(world), e);
                g_slot_checks++;
                if (!r.found || r.first != g_slot_check_first)
                {
                    g_slot_failures++;
                    std::printf("churn: FAIL: entity %llx came back the same frame without its slots\n",
                                static_cast<unsigned long long>(g_slot_check_guid));
                }
                g_slot_check_guid = 0;
            }

            if (g_removed.active && g_clock >= g_removed.back_at) { bring_back(world); }
            if (g_removed.active || g_clock < g_next_removal || g_candidates.empty()) { return; }
            g_next_removal = g_clock + REMOVAL_PERIOD;

            const u64_t guid = g_candidates[rand_u32() % g_candidates.size()];
            const ecs::entity_t e = guid_system::find(reg, guid);
            if (e == ecs::NULL_ENTITY || !reg.all_of<transform_t, mesh_renderer_t>(e)) { return; }

            const transform_t& t = reg.get<transform_t>(e);
            const ecs::entity_t parent_id = transform_system::parent(reg, e);
            const u64_t parent = parent_id != ecs::NULL_ENTITY ? guid_system::ensure(reg, parent_id) : 0;
            g_removed = {true,
                         guid,
                         parent,
                         t.local_position,
                         t.local_rotation,
                         t.local_scale,
                         reg.get<mesh_renderer_t>(e),
                         g_clock + REMOVAL_GAP};
            assets::pin(g_removed.renderer.mesh.handle);
            for (const asset_t<material_t>& m : g_removed.renderer.materials) { assets::pin(m.handle); }

            const renderer::scene::renderer_info_t r = renderer::scene::renderer_info(*renderer::scene::of(world), e);
            const u32_t first = r.found ? r.first : ~0u;
            reg.destroy(e);
            g_removals++;

            // every other one comes back in the same frame: the guid takes its slots back
            if (g_removals % 2 == 1)
            {
                bring_back(world);
                if (first != ~0u)
                {
                    g_slot_check_guid = guid;
                    g_slot_check_first = first;
                }
            }
        }

        void cycles(world_t& world)
        {
            ecs::registry_t& reg = world.registry;

            // births before deaths: a collect finds the newest load still in flight
            const f32 in_minute = std::fmod(g_clock, MINUTE);
            const bool births = g_clock >= g_next_cycle;
            if (births) { g_next_cycle += CYCLE_PERIOD; }
            if (births && in_minute < MINUTE - QUIET - 1.0f)
            {
                for (runtime_mesh_t& m : g_meshes)
                {
                    if (m.live || g_mesh_paths.empty()) { continue; }
                    m = {.live = true, .born = g_clock};
                    m.mesh = assets::load_async<mesh_t>(g_mesh_paths[g_next_path++ % g_mesh_paths.size()]);
                    if (g_next_path == g_mesh_paths.size()) { g_full_pass_at = g_clock + CYCLE_LIFETIME; }
                    for (ecs::entity_t& e : m.entities)
                    {
                        e = make_entity(world, random_position(0.05f, 0.3f),
                                        angle_axis(unit() * TWO_PI, vec3{0.0f, 1.0f, 0.0f}), {1.0f, 1.0f, 1.0f});
                        reg.emplace<mesh_renderer_t>(e, mesh_renderer_t{m.mesh, {}});
                    }
                    g_meshes_made++;
                    break;
                }
                for (runtime_light_t& l : g_lights)
                {
                    if (l.entity != ecs::NULL_ENTITY) { continue; }
                    l = {make_entity(world, random_position(0.1f, 0.4f), quat{}, {1.0f, 1.0f, 1.0f}), g_clock, false};
                    light_t light;
                    light.type = light_type_e::POINT;
                    light.color = {unit(), unit(), unit()};
                    light.range = 3.0f + 5.0f * unit();
                    reg.emplace<light_t>(l.entity, light);
                    g_lights_made++;
                    break;
                }
            }

            bool collect = false;
            for (runtime_mesh_t& m : g_meshes)
            {
                if (!m.live) { continue; }
                if (!m.resolved)
                {
                    m.resolved = std::all_of(std::begin(m.entities), std::end(m.entities),
                                             [&](ecs::entity_t e) { return resolved(world, e); });
                }
                if (g_clock - m.born <= CYCLE_LIFETIME) { continue; }
                for (const ecs::entity_t e : m.entities)
                {
                    if (reg.valid(e)) { reg.destroy(e); }
                }
                if (!m.resolved)
                {
                    g_meshes_unresolved++;
                    std::printf("churn: FAIL: runtime mesh %s never resolved\n",
                                assets::path_of(m.mesh.handle).c_str());
                }
                m = {};
                g_meshes_freed++;
                collect = true;
            }

            for (runtime_light_t& l : g_lights)
            {
                if (l.entity == ecs::NULL_ENTITY) { continue; }
                const f32 age = g_clock - l.born;
                if (age > CYCLE_LIFETIME)
                {
                    if (reg.valid(l.entity)) { reg.destroy(l.entity); }
                    l = {};
                }
                else if (age > CYCLE_LIFETIME * 0.5f && !l.moved)
                {
                    reg.get<transform_t>(l.entity).local_position = random_position(0.1f, 0.4f);
                    l.moved = true;
                }
            }

            // a second before the minute ends: the last mesh died and was collected seconds ago
            const u32_t minute = static_cast<u32_t>(g_clock / MINUTE);
            if (in_minute >= MINUTE - 1.0f && minute >= g_quiet_minute &&
                std::none_of(std::begin(g_meshes), std::end(g_meshes), [](const runtime_mesh_t& m) { return m.live; }))
            {
                g_quiet.push_back({g_clock, renderer::device::memory_usage()});
                g_quiet_minute = minute + 1;
            }

            if (collect)
            {
                const bool in_flight =
                    std::any_of(std::begin(g_meshes), std::end(g_meshes), [](const runtime_mesh_t& m)
                                { return m.live && assets::state(m.mesh.handle) != asset_state_e::READY; });
                g_collects_in_flight += in_flight ? 1 : 0;
                assets::collect();
            }
        }

        void churn(world_t& world, f32 dt)
        {
            if (g_config.churn == 0 || !renderer::scene::of(world)) { return; }

            g_owed += static_cast<f32>(g_config.churn) * dt;
            while (g_owed >= 1.0f && !g_sources.empty())
            {
                g_owed -= 1.0f;
                g_events++;
                spawn(world);
            }
            g_clock += dt;
            removals(world);
            cycles(world);

            if (static_cast<u32_t>(g_clock) > g_memory.size())
            {
                g_memory.push_back(renderer::device::memory_usage());
                g_growths.push_back(table_growths(world));
            }
        }

        void turn(world_t& world)
        {
            const f32 t =
                g_config.dir_light_seconds > 0.0f ? std::min(g_mover_clock, g_config.dir_light_seconds) : g_mover_clock;
            const f32 deg = g_config.dir_light_start + g_config.dir_light_turn * t;
            const quat q = angle_axis(deg * (TWO_PI / 360.0f), vec3{0.0f, 1.0f, 0.0f});
            for (const auto& [e, base] : g_turned)
            {
                if (!world.registry.valid(e) || !world.registry.all_of<transform_t>(e)) { continue; }
                world.registry.get<transform_t>(e).local_rotation = q * base;
            }
        }

        void move(world_t& world, f32 dt)
        {
            g_mover_clock += dt;
            for (const mover_t& m : g_movers)
            {
                if (!world.registry.valid(m.entity) || !world.registry.all_of<transform_t>(m.entity)) { continue; }
                const f32 a = m.phase + m.speed * g_mover_clock;
                world.registry.get<transform_t>(m.entity).local_position =
                    m.base + vec3{std::sin(a), 0.0f, std::cos(a) - 1.0f} * g_config.mover_amplitude;
            }
            // 1.5 m circles, 0.5 m up and down
            for (const mover_t& m : g_light_movers)
            {
                if (!world.registry.valid(m.entity) || !world.registry.all_of<transform_t>(m.entity)) { continue; }
                const f32 t = g_mover_clock * 0.6f + m.phase;
                world.registry.get<transform_t>(m.entity).local_position =
                    m.base + vec3{std::cos(t) * 1.5f, std::sin(t * 1.7f) * 0.5f, std::sin(t) * 1.5f};
            }
            if (!g_turned.empty()) { turn(world); }
        }
    } // namespace

    void start(world_t& world, const config_t& config)
    {
        g_config = config;
        if (config.churn > 0)
        {
            gather(world);
            g_memory.push_back(renderer::device::memory_usage());
            g_growths.push_back(table_growths(world));
            if (g_sources.empty()) { std::printf("churn: no loaded scene mesh to copy\n"); }
        }

        if (config.movers > 0)
        {
            std::vector<ecs::entity_t> all;
            for (auto [e, mr, t] : world.registry.view<mesh_renderer_t, transform_t>().each()) { all.push_back(e); }
            std::sort(all.begin(), all.end());
            for (u32_t i = 0; i < config.movers && !all.empty(); i++)
            {
                const u32_t pick = rand_u32() % all.size();
                const ecs::entity_t e = all[pick];
                all.erase(all.begin() + pick);
                g_movers.push_back(
                    {e, world.registry.get<transform_t>(e).local_position, unit() * TWO_PI, 1.0f + unit() * 2.0f});
            }
            std::printf("movers: %zu renderers, amplitude %.2f m\n", g_movers.size(), config.mover_amplitude);
        }
        if (config.animate_lights)
        {
            for (auto [e, l, t] : world.registry.view<light_t, transform_t>().each())
            {
                if (l.type != light_type_e::DIRECTIONAL)
                {
                    g_light_movers.push_back({e, t.local_position, unit() * TWO_PI, 0.6f});
                }
            }
            std::printf("animate lights: %zu lights\n", g_light_movers.size());
        }
        if (config.turn_dir_lights)
        {
            for (auto [e, l, t] : world.registry.view<light_t, transform_t>().each())
            {
                if (l.type == light_type_e::DIRECTIONAL) { g_turned.push_back({e, t.local_rotation}); }
            }
            turn(world);
            std::printf("dir-light turn: %zu lights, %.3f deg/s from %.3f deg\n", g_turned.size(),
                        g_config.dir_light_turn, g_config.dir_light_start);
        }
    }

    void step(world_t& world, f32 dt)
    {
        dt = std::min(dt, 0.1f);
        churn(world, dt);
        move(world, dt);
    }

    bool finish(world_t& world)
    {
        const renderer::scene::stats_t stats = renderer::scene::stats(world);
        if (g_config.movers > 0)
        {
            std::printf("movers: %zu renderers, TLAS %llu rebuilds / %llu refits\n", g_movers.size(),
                        static_cast<unsigned long long>(stats.tlas_rebuilds),
                        static_cast<unsigned long long>(stats.tlas_refits));
        }
        if (g_config.churn == 0) { return true; }

        const u64_t start = g_memory.front();
        const u64_t min = *std::min_element(g_memory.begin(), g_memory.end());
        const u64_t max = *std::max_element(g_memory.begin(), g_memory.end());
        const u64_t end = renderer::device::memory_usage();
        std::printf("churn: %u events in %.0f s, %zu runtime entities live, %u instances (%u slots), %u lights, "
                    "%u removals, %u meshes made / %u freed (%u collects with a load in flight), %u lights made\n",
                    g_events, g_clock, g_live.size(), stats.instances, stats.instance_capacity, stats.lights,
                    g_removals, g_meshes_made, g_meshes_freed, g_collects_in_flight, g_lights_made);
        std::printf("churn: memory %.1f MB at start, %.1f-%.1f MB, %.1f MB at the end\n", start / double(MB),
                    min / double(MB), max / double(MB), end / double(MB));

        bool ok = g_meshes_unresolved == 0 && g_slot_failures == 0;
        const u32_t seconds = static_cast<u32_t>(g_memory.size());
        if (g_growths.back() != g_growths.front())
        {
            std::printf("churn: table growths at second");
            for (u32_t i = 1; i < seconds; i++)
            {
                if (g_growths[i] != g_growths[i - 1]) { std::printf(" %u", i); }
            }
            std::printf("\n");
        }
        std::printf("churn: quiet memory per minute (MB):");
        for (const auto& [t, bytes] : g_quiet) { std::printf(" %.1f", bytes / double(MB)); }
        std::printf("\n");

        // settled: after the first minute and once every runtime mesh was loaded (scratch, table fragmentation)
        const f32 settled = g_mesh_paths.empty()    ? MINUTE
                            : g_full_pass_at < 0.0f ? -1.0f
                                                    : std::max(MINUTE, g_full_pass_at);
        std::vector<u64_t> after;
        bool checked = false;
        for (const auto& [t, bytes] : g_quiet)
        {
            if (settled >= 0.0f && t >= settled) { after.push_back(bytes); }
        }
        if (after.size() < MIN_QUIET)
        {
            std::printf("churn: %zu quiet samples after settling (%s), the checks need %u: run longer\n", after.size(),
                        g_full_pass_at < 0.0f ? "not every runtime mesh loaded yet" : fmt_seconds(settled).c_str(),
                        MIN_QUIET);
        }
        else
        {
            const u32_t from = static_cast<u32_t>(settled);
            const bool tables = g_growths.back() == g_growths[std::min(from, seconds - 1)];
            const u64_t base = after.front();
            const u64_t high = *std::max_element(after.begin(), after.end());
            const bool steady = high <= base + std::max<u64_t>(4 * MB, base / 100);
            std::printf("churn: after %u s: quiet memory %.1f-%.1f MB %s, table growths %u %s\n", from,
                        base / double(MB), high / double(MB), steady ? "steady" : "GROWING",
                        g_growths.back() - g_growths[std::min(from, seconds - 1)], tables ? "ok" : "GROWING");
            ok = ok && steady && tables;
            checked = true;
        }
        std::printf("churn: same-frame returns kept their slots %u / %u, runtime meshes never resolved %u: %s%s\n",
                    g_slot_checks - g_slot_failures, g_slot_checks, g_meshes_unresolved, ok ? "PASS" : "FAIL",
                    checked ? "" : " (memory and tables not checked)");

        if (g_removed.active) { bring_back(world); }
        for (const source_t& s : g_sources) { assets::unpin(s.mesh.handle); }
        for (const asset_t<material_t>& m : g_materials) { assets::unpin(m.handle); }
        return ok;
    }
} // namespace tau::runner::stress
