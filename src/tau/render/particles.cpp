#include "particles.h"

#include "tau/assets/material.h"
#include "tau/assets/shader.h"
#include "tau/log.h"
#include "tau/particles/particles_internal.h"
#include "tau/profiling.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/gi.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/post/aa.h"
#include "tau/render/regions.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace tau::renderer::particles
{
    using tau::particles::detail::birth_t;
    using tau::particles::detail::page_t;
    using tau::particles::detail::ring_t;
    using tau::particles::detail::state_t;

    namespace
    {
        constexpr const char* SIM_PATH = "engine://assets/shaders/particles.slang";
        constexpr const char* SORT_PATH = "engine://assets/shaders/particle_sort.slang";
        constexpr const char* LIGHT_PATH = "engine://assets/shaders/particle_light.slang";
        constexpr const char* DRAW_PATH = "engine://assets/shaders/particle_draw.slang";
        constexpr u32 BLOCK = TAU_PARTICLE_BLOCK;
        // a frame that comes late moves them at most this far
        constexpr f64 MAX_STEP = 0.5;

        struct pipelines_t
        {
            pipelines::family_h update;
            pipelines::family_h look;
            pipelines::pipeline_h args;
            pipelines::pipeline_h count;
            pipelines::pipeline_h scan;
            pipelines::pipeline_h sums;
            pipelines::pipeline_h scatter;
            // switch: full (as transparency's)
            pipelines::family_h light;
            // switch: pixel (some class drawn has a pixel() of its own)
            pipelines::family_h draw;
            pipelines::family_h draw_masked;
        };
        pipelines_t g_pipelines;

        // a class's groups in a table
        struct run_t
        {
            u32 particle_class = 0;
            u32 first = 0;
            u32 count = 0;
        };

        // a world's particles as this frame's views read them
        struct world_frame_t
        {
            const world_t* world = nullptr;
            VkDeviceAddress emitters = 0;
            // the living's groups, by class
            VkDeviceAddress groups = 0;
            u32 group_count = 0;
            f32 time = 0.0f;
            // some class has a pixel() of its own; some are seen by their emission alone
            bool pixel = false;
            bool glows = false;
            std::vector<run_t> runs;
            std::vector<u32> pages;
            graph::pass_h update;
            // per ring: in this frame
            std::vector<bool> ring_drawn;
        };
        std::vector<world_frame_t> g_frames;
        u32 g_frame_count = 0;

        struct view_stats_t
        {
            u32 slots = 0;
            // its regions drawing them
            u32 regions = 0;
            tau::particles::stats_t world;
        };
        history::view_map_t<view_stats_t> g_stats;

        // scratch, kept between frames
        struct entry_t
        {
            u32 particle_class = 0;
            gpu::ParticleGroup group;
        };
        std::vector<gpu::ParticleEmitterData> g_emitters;
        std::vector<gpu::ParticleSpawn> g_spawns;
        std::vector<entry_t> g_moving;
        std::vector<entry_t> g_seen;
        std::vector<gpu::ParticleGroup> g_groups;
        std::vector<run_t> g_runs;
        // per ring its emitter's index this frame, NONE: not simulated
        std::vector<u32> g_emitter_of;

        // a material as asked for since the frame began
        struct known_t
        {
            asset_handle_t material;
            // TAU_MATERIAL_CLASS_NONE: no particle class, or not built
            u32 particle_class = TAU_MATERIAL_CLASS_NONE;
            // its parameters this frame, 0: not uploaded yet
            VkDeviceAddress params = 0;
        };
        std::vector<known_t> g_known;

        u32 class_of(asset_t<material_t> handle)
        {
            const material_t* mat = assets::get(handle);
            if (!mat || mat->data.empty()) { return TAU_MATERIAL_CLASS_NONE; }
            const shader_t* shader = assets::get(mat->shader);
            if (!shader || shader->kind() != shader_kind_e::PARTICLE_CLASS) { return TAU_MATERIAL_CLASS_NONE; }
            return classes::index_of(mat->shader.handle.guid, class_kind_e::PARTICLE);
        }

        bool built(u32 particle_class)
        {
            return particle_class < TAU_PARTICLE_CLASS_MAX &&
                   pipelines::get(pipelines::kernel(g_pipelines.update, 0, particle_class)) != VK_NULL_HANDLE &&
                   pipelines::get(pipelines::kernel(g_pipelines.look, 0, particle_class)) != VK_NULL_HANDLE;
        }

        known_t& know(asset_t<material_t> handle)
        {
            const auto it = std::ranges::find(g_known, handle.handle, &known_t::material);
            if (it != g_known.end()) { return *it; }
            const u32 particle_class = class_of(handle);
            return g_known.emplace_back(
                known_t{handle.handle, built(particle_class) ? particle_class : TAU_MATERIAL_CLASS_NONE});
        }

        VkDeviceAddress params_of(asset_t<material_t> handle)
        {
            known_t& k = know(handle);
            if (k.params == 0)
            {
                const material_t* mat = assets::get(handle);
                k.params = upload_frame_data(mat->data.data(), mat->data.size());
            }
            return k.params;
        }

        // the groups of particles [from, to) of a ring, a block at a time
        void add_groups(const ring_t& r, u64 from, u64 to, u32 particle_class, u32 emitter, u32 spawn,
                        std::vector<entry_t>& out)
        {
            while (from < to)
            {
                const u32 slot = static_cast<u32>(from % r.capacity);
                const u32 lane = slot % BLOCK;
                const u32 count = static_cast<u32>(std::min<u64>(to - from, BLOCK - lane));
                out.push_back({
                    particle_class, {emitter, slot - lane, lane | ((lane + count) << TAU_PARTICLE_LANE_BITS), spawn}
                });
                from += count;
            }
        }

        // in the order of their classes, else as they came
        VkDeviceAddress upload_groups(std::span<const entry_t> entries, std::vector<run_t>& runs)
        {
            u32 counts[TAU_PARTICLE_CLASS_MAX] = {};
            for (const entry_t& e : entries) { counts[e.particle_class]++; }
            runs.clear();
            u32 next[TAU_PARTICLE_CLASS_MAX];
            u32 first = 0;
            for (u32 c = 0; c < TAU_PARTICLE_CLASS_MAX; c++)
            {
                next[c] = first;
                if (counts[c] != 0) { runs.push_back({c, first, counts[c]}); }
                first += counts[c];
            }
            g_groups.resize(entries.size());
            for (const entry_t& e : entries) { g_groups[next[e.particle_class]++] = e.group; }
            return upload_frame_data(g_groups.data(), g_groups.size() * sizeof(gpu::ParticleGroup));
        }

        void dispatch_runs(const graph::record_ctx_t& rc, pipelines::family_h family, std::span<const run_t> runs,
                           VkDeviceAddress params, u32 globals)
        {
            for (const run_t& r : runs)
            {
                if (!pipelines::bind(rc, pipelines::kernel(family, 0, r.particle_class), globals)) { continue; }
                pipelines::push(rc.cmd, {params, 0, r.first, 0});
                vkCmdDispatch(rc.cmd, r.count, 1, 1);
            }
        }

        struct update_t
        { VkDeviceAddress params = 0; };

        void record_update(const graph::record_ctx_t& rc, const void* data)
        {
            const update_t& u = *static_cast<const update_t*>(data);
            dispatch_runs(rc, g_pipelines.update, graph::pass_list<update_t, run_t>(data), u.params,
                          frame::view_globals_offset(0));
        }

        // a list's buffers
        struct view_pass_t
        {
            u32 view_hash = 0;
            u32 region = 0;
            graph::buffer_h predicate;
            // slots to sort: the groups', the culled and the dead among them
            u32 count = 0;
            graph::buffer_h sprites;
            graph::buffer_h keys[2];
            graph::buffer_h counters;
            graph::buffer_h counts;
            graph::buffer_h sums;
            VkDeviceAddress emitters = 0;
            VkDeviceAddress groups = 0;
            f32 time = 0.0f;
            vec4 planes[TAU_PARTICLE_PLANES];
            u32 plane_count = 0;
            VkDeviceAddress surfaces = 0;
            u32 surface_count = 0;
            frame::world_targets_t::lights_t lights;
            bool full = false;
            bool fogged = false;
        };

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& p = *static_cast<const view_pass_t*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, p.counters), 0, sizeof(gpu::ParticleCounters), 0);
        }

        void record_look(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& p = *static_cast<const view_pass_t*>(data);
            gpu::ParticleParams params = {
                .emitters = p.emitters,
                .groups = p.groups,
                .sprites = graph::address(*rc.graph, p.sprites),
                .keys = graph::address(*rc.graph, p.keys[0]),
                .counters = graph::address(*rc.graph, p.counters),
                .surfaces = p.surfaces,
                .surface_count = p.surface_count,
                .piece_bits = static_cast<u32>(std::bit_width(p.surface_count)),
                .time = p.time,
                .plane_count = p.plane_count,
            };
            std::copy_n(p.planes, p.plane_count, params.planes);
            const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
            const u32 globals = frame::view_globals_offset(p.view_hash);
            regions::begin_if_seen(rc, p.predicate, p.region);
            dispatch_runs(rc, g_pipelines.look, graph::pass_list<view_pass_t, run_t>(data), address, globals);
            graph::compute_barrier(rc.cmd);
            if (pipelines::bind(rc, g_pipelines.args, globals))
            {
                pipelines::push(rc.cmd, {address, 0, 0, 0});
                vkCmdDispatch(rc.cmd, 1, 1, 1);
            }
            regions::end_if_seen(rc, p.region);
        }

        // reads, writes and what they overwrite, between two dispatches of the sort
        void sort_barrier(VkCommandBuffer cmd)
        {
            graph::memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        u32 tiles_of(u32 count) { return (count + TAU_SORT_TILE - 1) / TAU_SORT_TILE; }
        u32 blocks_of(u32 count) { return (tiles_of(count) * TAU_SORT_DIGITS + TAU_SORT_SCAN - 1) / TAU_SORT_SCAN; }

        // keys[0] into keys[TAU_SORT_PASSES % 2]: the first pass over every slot, the others over the sprites seen
        void record_sort(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& p = *static_cast<const view_pass_t*>(data);
            const u32 globals = frame::view_globals_offset(p.view_hash);
            const struct
            {
                pipelines::pipeline_h pipeline;
                u32 groups;
                // ParticleCounters', 0: always that many
                size_t indirect;
            } steps[] = {
                {g_pipelines.count, tiles_of(p.count), offsetof(gpu::ParticleCounters, sort_tiles)},
                {g_pipelines.scan, blocks_of(p.count), offsetof(gpu::ParticleCounters, sort_blocks)},
                {g_pipelines.sums, 1, 0},
                {g_pipelines.scatter, tiles_of(p.count), offsetof(gpu::ParticleCounters, sort_tiles)},
            };
            const VkBuffer counters = graph::buffer(*rc.graph, p.counters);
            regions::begin_if_seen(rc, p.predicate, p.region);
            for (u32 pass = 0; pass < TAU_SORT_PASSES; pass++)
            {
                const gpu::SortParams params = {
                    .src = graph::address(*rc.graph, p.keys[pass % 2]),
                    .dst = graph::address(*rc.graph, p.keys[(pass + 1) % 2]),
                    .counts = graph::address(*rc.graph, p.counts),
                    .sums = graph::address(*rc.graph, p.sums),
                    .live = pass == 0
                                ? 0
                                : graph::address(*rc.graph, p.counters) + offsetof(gpu::ParticleCounters, visible),
                    .count = p.count,
                    .shift = pass * TAU_SORT_BITS,
                    .skip = TAU_PARTICLE_KEY_NONE,
                };
                const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
                for (const auto& step : steps)
                {
                    if (!pipelines::bind(rc, step.pipeline, globals)) { continue; }
                    pipelines::push(rc.cmd, {address, 0, 0, 0});
                    if (pass == 0 || step.indirect == 0) { vkCmdDispatch(rc.cmd, step.groups, 1, 1); }
                    else
                    {
                        vkCmdDispatchIndirect(rc.cmd, counters, step.indirect);
                    }
                    if (pass + 1 < TAU_SORT_PASSES || &step != &steps[3]) { sort_barrier(rc.cmd); }
                }
            }
            regions::end_if_seen(rc, p.region);
        }

        void record_light(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& p = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::ParticleLightParams params = {
                .sprites = graph::address(g, p.sprites),
                .order = graph::address(g, p.keys[TAU_SORT_PASSES % 2]),
                .counters = graph::address(g, p.counters),
                .emitters = p.emitters,
                .lights = light_grid::refs(g, p.lights),
                .fog = p.fogged ? 1u : 0u,
            };
            if (!pipelines::bind(rc, pipelines::kernel(g_pipelines.light, p.full ? 1 : 0),
                                 frame::view_globals_offset(p.view_hash)))
            {
                return;
            }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            // no groups without sprites: a region's too
            vkCmdDispatchIndirect(rc.cmd, graph::buffer(g, p.counters), offsetof(gpu::ParticleCounters, light_groups));
        }

        world_frame_t* frame_of(const world_t& world)
        {
            for (u32 i = 0; i < g_frame_count; i++)
            {
                if (g_frames[i].world == &world) { return &g_frames[i]; }
            }
            return nullptr;
        }

        void use_pages(graph::graph_t& g, graph::pass_h pass, const state_t& s, std::span<const u32> pages,
                       graph::access_e access)
        {
            for (const u32 i : pages)
            {
                const page_t& p = s.pages[i];
                const graph::buffer_h h =
                    graph::import_buffer(g, "Particles", reinterpret_cast<VkBuffer>(p.buffer),
                                         VkDeviceSize(p.blocks) * BLOCK * sizeof(gpu::Particle), p.address);
                graph::use(g, pass, h, access);
            }
        }

        // the ring as an emitter of this frame; false: its class is not there
        bool add_emitter(const state_t& s, const ring_t& r, u32& particle_class)
        {
            particle_class = know(r.material).particle_class;
            if (particle_class == TAU_MATERIAL_CLASS_NONE) { return false; }
            const mat4 to_world = r.local ? r.to_world : mat4{};
            vec3 down = {0.0f, -1.0f, 0.0f};
            if (r.local) { down = transform_dir(transpose(r.to_world), down); }
            const f32 len = length(down);
            gpu::ParticleEmitterData e = {
                .to_world = to_mat3x4(to_world),
                .down = len > 1e-9f ? down * (1.0f / len) : vec3{0.0f, -1.0f, 0.0f},
                .params = params_of(r.material),
                .slots = s.pages[r.page].address + VkDeviceSize(r.first) * sizeof(gpu::Particle),
                .particle_class = particle_class,
            };
            if (r.light != particle_light_e::NONE) { e.flags |= TAU_PARTICLE_LIT; }
            if (r.light == particle_light_e::ROUND) { e.flags |= TAU_PARTICLE_ROUND; }
            if (classes::particle_pixel(particle_class)) { e.flags |= TAU_PARTICLE_PIXEL; }
            g_emitters.push_back(e);
            return true;
        }
    } // namespace

    void init()
    {
        g_pipelines.update = pipelines::find_family(SIM_PATH, "cs_particle_update", {}, class_kind_e::PARTICLE);
        g_pipelines.look = pipelines::find_family(SIM_PATH, "cs_particle_look", {}, class_kind_e::PARTICLE);
        g_pipelines.args = pipelines::find(SIM_PATH, "cs_particle_args");
        g_pipelines.count = pipelines::find(SORT_PATH, "cs_sort_count");
        g_pipelines.scan = pipelines::find(SORT_PATH, "cs_sort_scan");
        g_pipelines.sums = pipelines::find(SORT_PATH, "cs_sort_sums");
        g_pipelines.scatter = pipelines::find(SORT_PATH, "cs_sort_scatter");
        g_pipelines.light = pipelines::find_family(LIGHT_PATH, "cs_particle_light", {"full"});
        g_pipelines.draw = pipelines::find_family(DRAW_PATH, "fs_particle", {"pixel"});
        g_pipelines.draw_masked = pipelines::find_family(DRAW_PATH, "fs_particle_masked", {"pixel"});
    }

    void shutdown()
    {
        g_pipelines = {};
        g_frames.clear();
        g_known.clear();
        g_frame_count = 0;
        g_stats.clear();
    }

    void begin_frame()
    {
        g_frame_count = 0;
        g_known.clear();
    }

    bool usable(asset_t<material_t> material) { return know(material).particle_class != TAU_MATERIAL_CLASS_NONE; }

    bool create_page(page_t& page)
    {
        const VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = VkDeviceSize(page.blocks) * BLOCK * sizeof(gpu::Particle),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        };
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        if (device::create_buffer(info, {.usage = VMA_MEMORY_USAGE_AUTO}, {device::memory_category::PARTICLES, "slots"},
                                  buffer, allocation) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("PARTICLES", "Out of device memory for {} bytes of particles", info.size);
            return false;
        }
        device::name(buffer, VK_OBJECT_TYPE_BUFFER, "Particles");
        page.buffer = reinterpret_cast<u64>(buffer);
        page.allocation = allocation;
        page.address = get_buffer_address(buffer);
        return true;
    }

    void destroy_page(page_t& page)
    {
        deletion::retire(
            deletion::buffer(reinterpret_cast<VkBuffer>(page.buffer), static_cast<VmaAllocation>(page.allocation)));
        page.buffer = 0;
        page.allocation = nullptr;
        page.address = 0;
    }

    void build(graph::graph_t& g, world_t& world)
    {
        state_t* s = world_access_t::particles(world);
        if (!s) { return; }
        ZoneScopedN("Particles");
        g_emitters.clear();
        g_spawns.clear();
        g_moving.clear();
        g_seen.clear();

        if (g_frame_count == g_frames.size()) { g_frames.emplace_back(); }
        world_frame_t& f = g_frames[g_frame_count];
        f.world = &world;
        f.pages.clear();
        f.runs.clear();
        f.update = {};
        f.time = static_cast<f32>(s->time);
        f.pixel = false;
        f.glows = false;
        f.ring_drawn.assign(s->rings.size(), false);

        g_emitter_of.assign(s->rings.size(), tau::particles::detail::NONE);
        for (u32 i = 0; i < s->rings.size(); i++)
        {
            const ring_t& r = s->rings[i];
            // an emitter's index is 16 bits in a sprite
            if (!r.used || r.head == r.tail || g_emitters.size() > std::numeric_limits<u16>::max()) { continue; }
            u32 particle_class = 0;
            if (!add_emitter(*s, r, particle_class)) { continue; }
            const u32 emitter = static_cast<u32>(g_emitters.size() - 1);
            g_emitter_of[i] = emitter;
            f.ring_drawn[i] = true;
            f.pixel = f.pixel || (g_emitters.back().flags & TAU_PARTICLE_PIXEL) != 0;
            f.glows = f.glows || r.light == particle_light_e::NONE;
            if (std::ranges::find(f.pages, r.page) == f.pages.end()) { f.pages.push_back(r.page); }
            add_groups(r, r.tail, r.head, particle_class, emitter, TAU_PARTICLE_SPAWN_NONE, g_seen);
            const u64 drawn = std::clamp(r.drawn, r.tail, r.head);
            if (s->owed_dt > 0.0)
            {
                add_groups(r, r.tail, drawn, particle_class, emitter, TAU_PARTICLE_SPAWN_NONE, g_moving);
            }
        }
        for (const birth_t& b : s->births)
        {
            const u32 emitter = g_emitter_of[b.ring];
            if (emitter == tau::particles::detail::NONE) { continue; }
            const ring_t& r = s->rings[b.ring];
            // without its first ones when they died waiting: their slots are free again
            add_groups(r, std::max(b.first, r.tail), b.first + b.count, g_emitters[emitter].particle_class, emitter,
                       static_cast<u32>(g_spawns.size()), g_moving);
            g_spawns.push_back({
                .to_space = to_mat3x4(b.to_space),
                .velocity = b.velocity,
                .scale = b.scale,
                .seed = r.seed,
                .index = static_cast<u32>(b.first),
                .slot = static_cast<u32>(b.first % r.capacity),
                .capacity = r.capacity,
                .age = static_cast<f32>(s->time - b.at),
                .age_step = static_cast<f32>(b.step),
                .lifetime = b.lifetime,
                .lifetime_random = b.lifetime_random,
            });
        }
        if (g_seen.empty()) { return; }
        // what a view can sort: a ring may touch a block twice, so a full world is a few over
        g_seen.resize(std::min<size_t>(g_seen.size(), TAU_SORT_MAX / BLOCK));
        g_frame_count++;
        f.group_count = static_cast<u32>(g_seen.size());
        f.emitters = upload_frame_data(g_emitters.data(), g_emitters.size() * sizeof(gpu::ParticleEmitterData));
        f.groups = upload_groups(g_seen, f.runs);
        if (g_moving.empty()) { return; }

        gpu::ParticleParams params = {
            .emitters = f.emitters,
            .groups = upload_groups(g_moving, g_runs),
            .spawns =
                g_spawns.empty() ? 0 : upload_frame_data(g_spawns.data(), g_spawns.size() * sizeof(gpu::ParticleSpawn)),
            .dt = static_cast<f32>(std::min(s->owed_dt, MAX_STEP)),
            .time = f.time,
        };
        f.update =
            graph::add_pass(g, "ParticleUpdate", &record_update, update_t{upload_frame_data(&params, sizeof(params))},
                            std::span<const run_t>(g_runs));
        use_pages(g, f.update, *s, f.pages, graph::access_e::STORAGE_READ_WRITE);
    }

    void commit(const graph::graph_t& g, world_t& world)
    {
        state_t* s = world_access_t::particles(world);
        const world_frame_t* f = frame_of(world);
        if (!s) { return; }
        if (f && f->update.valid() && graph::failed(g, f->update)) { return; }
        s->owed_dt = 0.0;
        if (!f) { return; }
        for (u32 i = 0; i < s->rings.size(); i++)
        {
            if (f->ring_drawn[i]) { s->rings[i].drawn = s->rings[i].head; }
        }
        std::erase_if(s->births, [&](const birth_t& b) { return f->ring_drawn[b.ring]; });
    }

    bool any(const frame::view_targets_t& t)
    {
        g_stats.get(t.view.name_hash) = {};
        return t.world && frame_of(*t.world) && t.settings->debug.lighting.particles && t.scene_color.valid() &&
               t.scene_depth.valid();
    }

    sprites_t add(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, const list_t& list)
    {
        using graph::access_e;
        const state_t* s = world_access_t::particles(*t.world);
        const world_frame_t* f = frame_of(*t.world);
        if (!s || !f) { return {}; }
        // what only glows is in the mask of the modes that would lose it
        const pipelines::family_h family =
            f->glows && aa::reads_coverage(t.view.aa_mode) ? g_pipelines.draw_masked : g_pipelines.draw;
        const pipelines::pipeline_h draw = pipelines::kernel(family, f->pixel ? 1 : 0);
        // still compiling: a pass without it would fail
        if (pipelines::get(draw) == VK_NULL_HANDLE) { return {}; }
        ZoneScopedN("Particles");
        assert(list.planes.size() <= TAU_PARTICLE_PLANES && list.surfaces.size() < TAU_PARTICLE_PIECES);
        const u32 count = f->group_count * BLOCK;

        view_pass_t p = {
            .view_hash = list.view_hash,
            .region = list.region,
            .predicate = list.region != 0 ? t.regions.counts : graph::buffer_h{},
            .count = count,
            .emitters = f->emitters,
            .groups = f->groups,
            .time = f->time,
            .plane_count = static_cast<u32>(list.planes.size()),
            .surfaces = list.surfaces.empty() ? 0 : upload_frame_data(list.surfaces.data(), list.surfaces.size_bytes()),
            .surface_count = static_cast<u32>(list.surfaces.size()),
            .lights = list.lights,
            .full = list.full,
            .fogged = list.fogged,
        };
        std::ranges::copy(list.planes, p.planes);
        const auto buffer = [&](const char* name, VkDeviceSize size)
        { return graph::create_buffer(g, name, {.size = size}); };
        p.sprites = buffer("ParticleSprites", VkDeviceSize(count) * sizeof(gpu::ParticleSprite));
        p.keys[0] = buffer("ParticleKeys", VkDeviceSize(count) * 8);
        p.keys[1] = buffer("ParticleKeysSorted", VkDeviceSize(count) * 8);
        p.counters = buffer("ParticleCounters", sizeof(gpu::ParticleCounters));
        p.counts = buffer("ParticleSortCounts", VkDeviceSize(tiles_of(count)) * TAU_SORT_DIGITS * 4);
        p.sums = buffer("ParticleSortSums", VkDeviceSize(blocks_of(count)) * 4);
        const graph::buffer_h order = p.keys[TAU_SORT_PASSES % 2];
        const auto conditional = [&](graph::pass_h pass)
        {
            if (p.predicate.valid()) { graph::use(g, pass, p.predicate, access_e::CONDITIONAL); }
        };

        const graph::pass_h clear = graph::add_pass(g, "ParticleClear", &record_clear, p);
        graph::use(g, clear, p.counters, access_e::TRANSFER_DST);

        const graph::pass_h look = graph::add_pass(g, "ParticleLook", &record_look, p, std::span<const run_t>(f->runs));
        use_pages(g, look, *s, f->pages, access_e::STORAGE_READ);
        graph::use(g, look, p.sprites, access_e::STORAGE_WRITE);
        graph::use(g, look, p.keys[0], access_e::STORAGE_WRITE);
        graph::use(g, look, p.counters, access_e::STORAGE_READ_WRITE);
        conditional(look);

        const graph::pass_h sort = graph::add_pass(g, "ParticleSort", &record_sort, p);
        graph::use(g, sort, p.keys[0], access_e::STORAGE_READ_WRITE);
        graph::use(g, sort, p.keys[1], access_e::STORAGE_WRITE);
        graph::use(g, sort, p.counts, access_e::STORAGE_WRITE);
        graph::use(g, sort, p.sums, access_e::STORAGE_WRITE);
        graph::use(g, sort, p.counters, access_e::STORAGE_READ);
        graph::use(g, sort, p.counters, access_e::INDIRECT);
        conditional(sort);

        const graph::pass_h light = graph::add_pass(g, "ParticleLight", &record_light, p);
        graph::use(g, light, p.sprites, access_e::STORAGE_READ_WRITE);
        graph::use(g, light, order, access_e::STORAGE_READ);
        graph::use(g, light, p.counters, access_e::STORAGE_READ);
        graph::use(g, light, p.counters, access_e::INDIRECT);
        // the lights' rays where they have no shadow maps
        frame::use_tables(g, light, w);
        light_grid::use(g, light, p.lights);
        dir_light_shadows::use(g, light, t.dir_light);
        light_shadows::use(g, light, w.local_shadows);
        sky::use(g, light, w.sky);
        gi::use(g, light, w);
        volumetrics::use(g, light, t);
        if (list.region != 0) { volumetrics::use_region_grid(g, light); }

        view_stats_t& view_stats = g_stats.get(t.view.name_hash);
        view_stats.slots += count;
        view_stats.regions += list.region != 0 ? 1 : 0;
        view_stats.world = tau::particles::stats(*t.world);
        t.covered = true;
        return {.pipeline = draw,
                .emitters = f->emitters,
                .sprites = p.sprites,
                .order = order,
                .counters = p.counters,
                .clip = list.clip,
                .view_hash = list.view_hash,
                .steady = t.view.aa_mode == aa_mode_e::SMAA_T2X,
                .pieces = p.surface_count + 1};
    }

    void use(graph::graph_t& g, graph::pass_h pass, const sprites_t& s, graph::image_h depth)
    {
        using graph::access_e;
        graph::use(g, pass, depth, access_e::SAMPLED, graph::load_e::LOAD, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        graph::use(g, pass, s.sprites, access_e::STORAGE_READ);
        graph::use(g, pass, s.order, access_e::STORAGE_READ);
        graph::use(g, pass, s.counters, access_e::INDIRECT);
    }

    VkDeviceAddress upload(const graph::record_ctx_t& rc, const sprites_t& s, graph::image_h depth)
    {
        const gpu::ParticleDrawParams params = {
            .sprites = graph::address(*rc.graph, s.sprites),
            .order = graph::address(*rc.graph, s.order),
            .emitters = s.emitters,
            .depth = graph::sampled_id(*rc.graph, depth),
            .steady = s.steady ? 1u : 0u,
            .clip = s.clip,
        };
        return upload_frame_data(&params, sizeof(params));
    }

    void draw(const graph::record_ctx_t& rc, const sprites_t& s, VkDeviceAddress params, u32 piece)
    {
        if (!pipelines::bind(rc, s.pipeline, frame::view_globals_offset(s.view_hash))) { return; }
        pipelines::push(rc.cmd, {params, 0, 0, 0});
        vkCmdDrawIndirect(rc.cmd, graph::buffer(*rc.graph, s.counters),
                          offsetof(gpu::ParticleCounters, draws) + VkDeviceSize(piece) * 4 * sizeof(u32), 1, 0);
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const view_stats_t* v = g_stats.find(view_hash);
        if (!v || v->slots == 0) { return; }
        out.line("particles: {} alive in {} rings ({} playing), {} slots looked at{}, {:.1f} MB", v->world.alive,
                 v->world.rings, v->world.playing, v->slots,
                 v->regions != 0 ? fmt::format(", {} view regions drawing theirs", v->regions) : std::string(),
                 static_cast<f64>(v->world.slots) * sizeof(gpu::Particle) / (1024.0 * 1024.0));
    }
} // namespace tau::renderer::particles
