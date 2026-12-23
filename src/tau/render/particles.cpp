#include "particles.h"

#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/particles/particles_internal.h"
#include "tau/particles/pixels.h"
#include "tau/particles/programs.h"
#include "tau/profiling.h"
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
#include "tau/systems/force_field.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::particles
{
    using tau::particles::detail::birth_t;
    using tau::particles::detail::block_t;
    using tau::particles::detail::MAX_STEP;
    using tau::particles::detail::NO_PLACE;
    using tau::particles::detail::NONE;
    using tau::particles::detail::own_block_t;
    using tau::particles::detail::page_t;
    using tau::particles::detail::pixel_pipelines_t;
    using tau::particles::detail::plan_t;
    using tau::particles::detail::program_t;
    using tau::particles::detail::ring_t;
    using tau::particles::detail::state_t;

    namespace
    {
        constexpr const char* ARGS_PATH = "engine://assets/shaders/particles.slang";
        constexpr const char* SORT_PATH = "engine://assets/shaders/particle_sort.slang";
        constexpr const char* LIGHT_PATH = "engine://assets/shaders/particle_light.slang";
        constexpr const char* DRAW_PATH = "engine://assets/shaders/particle_draw.slang";
        constexpr const char* HALF_PATH = "engine://assets/shaders/particle_half.slang";
        constexpr u32 BLOCK = TAU_PARTICLE_BLOCK;
        // a page: its slots, then a count for each block, read by rings that others start
        constexpr VkDeviceSize BLOCK_BYTES = BLOCK * sizeof(gpu::Particle);

        VkDeviceSize page_bytes(const page_t& p) { return p.blocks * (BLOCK_BYTES + sizeof(u32)); }
        VkDeviceSize count_offset(const page_t& p, const ring_t& r)
        { return p.blocks * BLOCK_BYTES + r.first / BLOCK * sizeof(u32); }

        struct pipelines_t
        {
            pipelines::pipeline_h args;
            pipelines::pipeline_h count;
            pipelines::pipeline_h scan;
            pipelines::pipeline_h sums;
            pipelines::pipeline_h scatter;
            // switch: full (as transparency's)
            pipelines::family_h light;
            // the engine's pixel; as soon as some emitter drawn has steps of its own: pixels.h's
            pixel_pipelines_t draw;
            pipelines::pipeline_h half_depth;
            pipelines::pipeline_h over;
        };
        pipelines_t g_pipelines;

        // the groups in a table that one kernel runs over
        struct run_t
        {
            pipelines::pipeline_h kernel;
            u32 first = 0;
            u32 count = 0;
            // after all of the levels before
            u32 level = 0;
        };

        // a new ring's slots or count
        struct clear_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            VkDeviceSize size = 0;
        };

        // a world's particles as this frame's views read them
        struct world_frame_t
        {
            const world_t* world = nullptr;
            VkDeviceAddress emitters = 0;
            // the living's groups, by kernel
            VkDeviceAddress groups = 0;
            u32 group_count = 0;
            f32 time = 0.0f;
            // some have pixels of their own; some are seen by their emission alone
            bool pixel = false;
            bool glows = false;
            // some may go into a layer
            bool half = false;
            std::vector<run_t> runs;
            std::vector<u32> pages;
            graph::pass_h clear;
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
            // layers at half resolution, theirs too
            u32 layers = 0;
            tau::particles::stats_t world;
        };
        history::view_map_t<view_stats_t> g_stats;

        // scratch, kept between frames
        struct entry_t
        {
            // into g_kernels
            u32 kernels = 0;
            u32 level = 0;
            gpu::ParticleGroup group;
        };
        struct kernels_t
        {
            pipelines::pipeline_h update;
            pipelines::pipeline_h look;
        };
        std::vector<gpu::ParticleEmitterData> g_emitters;
        std::vector<gpu::ParticleSpawn> g_spawns;
        std::vector<gpu::ParticleStarted> g_started;
        std::vector<clear_t> g_clears;
        // the pages in the world's graph
        std::vector<graph::buffer_h> g_pages;
        // the world's force fields
        VkDeviceAddress g_fields = 0;
        u32 g_field_count = 0;
        std::vector<entry_t> g_moving;
        std::vector<entry_t> g_seen;
        std::vector<gpu::ParticleGroup> g_groups;
        std::vector<run_t> g_runs;
        std::vector<u32> g_next;
        std::vector<u8> g_block;
        // since the frame began, each pair once
        std::vector<kernels_t> g_kernels;
        // per ring its emitter's index this frame, NONE: not simulated
        std::vector<u32> g_emitter_of;

        // a program (particles/programs.h) as asked for since the frame began
        struct known_t
        {
            u32 program = NONE;
            // into g_kernels, NONE: not there
            u32 kernels = NONE;
            // its parameters this frame, 0: not uploaded yet
            VkDeviceAddress params = 0;
        };
        std::vector<known_t> g_known;

        // NONE: one of them is not built
        u32 kernels_of(pipelines::pipeline_h update, pipelines::pipeline_h look)
        {
            if (pipelines::get(update) == VK_NULL_HANDLE || pipelines::get(look) == VK_NULL_HANDLE) { return NONE; }
            const auto it = std::ranges::find_if(g_kernels, [&](const kernels_t& k)
                                                 { return k.update == update && k.look == look; });
            if (it != g_kernels.end()) { return static_cast<u32>(it - g_kernels.begin()); }
            g_kernels.push_back({update, look});
            return static_cast<u32>(g_kernels.size() - 1);
        }

        known_t& know(const ring_t& r)
        {
            const auto it = std::ranges::find(g_known, r.program, &known_t::program);
            if (it != g_known.end()) { return *it; }
            const program_t& p = tau::particles::detail::program(r.program);
            return g_known.emplace_back(known_t{.program = r.program, .kernels = kernels_of(p.update, p.look)});
        }

        VkDeviceAddress upload_block(const block_t& block)
        {
            g_block = block.bytes;
            for (const block_t::texture_ref_t& t : block.textures)
            {
                // none until it is loaded
                const texture_t* texture = assets::get(t.texture);
                if (texture) { std::memcpy(g_block.data() + t.offset, &texture->bindless_id, sizeof(u32)); }
            }
            if (!block.keys.empty())
            {
                const VkDeviceAddress keys = upload_frame_data(block.keys.data(), block.keys.size() * sizeof(f32));
                for (const block_t::curve_ref_t& c : block.curves)
                {
                    const VkDeviceAddress first = keys + c.first * sizeof(f32);
                    std::memcpy(g_block.data() + c.offset, &first, sizeof(first));
                }
            }
            return upload_frame_data(g_block.data(), g_block.size());
        }

        VkDeviceAddress params_of(known_t& k)
        {
            if (k.params != 0) { return k.params; }
            k.params = upload_block(tau::particles::detail::program(k.program).plan.block);
            return k.params;
        }

        // the groups of particles [from, to) of a ring, a block at a time
        void add_groups(const ring_t& r, u64 from, u64 to, u32 kernels, u32 emitter, u32 spawn,
                        std::vector<entry_t>& out)
        {
            while (from < to)
            {
                const u32 slot = static_cast<u32>(from % r.capacity);
                const u32 lane = slot % BLOCK;
                const u32 count = static_cast<u32>(std::min<u64>(to - from, BLOCK - lane));
                out.push_back({
                    kernels,
                    r.level,
                    {emitter, slot - lane, lane | ((lane + count) << TAU_PARTICLE_LANE_BITS), spawn}
                });
                from += count;
            }
        }

        // a run per level and kernel, inside it as they came
        VkDeviceAddress upload_groups(std::span<const entry_t> entries, pipelines::pipeline_h kernels_t::* kernel,
                                      std::vector<run_t>& runs)
        {
            const u32 kernels = static_cast<u32>(g_kernels.size());
            u32 levels = 0;
            for (const entry_t& e : entries) { levels = std::max(levels, e.level + 1); }
            g_next.assign(static_cast<size_t>(levels) * kernels, 0);
            for (const entry_t& e : entries) { g_next[e.level * kernels + e.kernels]++; }
            runs.clear();
            u32 first = 0;
            for (u32 k = 0; k < g_next.size(); k++)
            {
                const u32 count = std::exchange(g_next[k], first);
                if (count != 0) { runs.push_back({g_kernels[k % kernels].*kernel, first, count, k / kernels}); }
                first += count;
            }
            g_groups.resize(entries.size());
            for (const entry_t& e : entries) { g_groups[g_next[e.level * kernels + e.kernels]++] = e.group; }
            return upload_frame_data(g_groups.data(), g_groups.size() * sizeof(gpu::ParticleGroup));
        }

        // reads, writes and what they overwrite, between two dispatches of a pass
        void dispatch_barrier(VkCommandBuffer cmd)
        {
            graph::memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        void dispatch_runs(const graph::record_ctx_t& rc, std::span<const run_t> runs, VkDeviceAddress params,
                           u32 globals)
        {
            u32 level = 0;
            for (const run_t& r : runs)
            {
                if (std::exchange(level, r.level) != r.level) { dispatch_barrier(rc.cmd); }
                if (!pipelines::bind(rc, r.kernel, globals)) { continue; }
                pipelines::push(rc.cmd, {params, 0, r.first, 0});
                vkCmdDispatch(rc.cmd, r.count, 1, 1);
            }
        }

        struct update_t
        {
            VkDeviceAddress params = 0;
            u32 globals_offset = 0;
        };

        void record_clear_rings(const graph::record_ctx_t& rc, const void* data)
        {
            for (const clear_t& c : graph::pass_list<update_t, clear_t>(data))
            {
                vkCmdFillBuffer(rc.cmd, c.buffer, c.offset, c.size, 0);
            }
        }

        void record_update(const graph::record_ctx_t& rc, const void* data)
        {
            const update_t& u = *static_cast<const update_t*>(data);
            dispatch_runs(rc, graph::pass_list<update_t, run_t>(data), u.params, u.globals_offset);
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
            u32 layered = 0;
            // the layers' density, a tile each
            graph::image_h front[2];
            VkExtent2D front_size{};
            frame::world_targets_t::lights_t lights;
            bool full = false;
            bool fogged = false;
        };

        u32 piece_bits(const view_pass_t& p) { return static_cast<u32>(std::bit_width(p.surface_count)); }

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
                .piece_bits = piece_bits(p),
                .time = p.time,
                .plane_count = p.plane_count,
                .layered = p.layered,
            };
            std::copy_n(p.planes, p.plane_count, params.planes);
            const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
            const u32 globals = frame::view_globals_offset(p.view_hash);
            regions::begin_if_seen(rc, p.predicate, p.region);
            dispatch_runs(rc, graph::pass_list<view_pass_t, run_t>(data), address, globals);
            graph::compute_barrier(rc.cmd);
            if (pipelines::bind(rc, g_pipelines.args, globals))
            {
                pipelines::push(rc.cmd, {address, 0, 0, 0});
                vkCmdDispatch(rc.cmd, 1, 1, 1);
            }
            regions::end_if_seen(rc, p.region);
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
                    if (pass + 1 < TAU_SORT_PASSES || &step != &steps[3]) { dispatch_barrier(rc.cmd); }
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
                .piece_bits = piece_bits(p),
                .layered = p.layered,
                .front = {graph::sampled_id(g, p.front[0]), graph::sampled_id(g, p.front[1])},
                .front_size = {p.front_size.width, p.front_size.height},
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

        // the pieces that get a layer: the one behind all glass, then the deepest
        u32 layered_pieces(std::span<const gpu::ParticleSurface> surfaces)
        {
            const u32 pieces = static_cast<u32>(surfaces.size()) + 1;
            if (pieces <= TAU_PARTICLE_LAYERS) { return (1u << pieces) - 1u; }
            const auto depth = [&](u32 k)
            { return surfaces[k - 1].distance - (k < surfaces.size() ? surfaces[k].distance : 0.0f); };
            u32 out = 1;
            for (u32 n = 1; n < TAU_PARTICLE_LAYERS; n++)
            {
                u32 best = 0;
                for (u32 k = 1; k < pieces; k++)
                {
                    if (((out >> k) & 1u) == 0 && (best == 0 || depth(k) > depth(best))) { best = k; }
                }
                out |= 1u << best;
            }
            return out;
        }

        // of a target 1 / scale the view's size: a texel exactly scale pixels, at an odd size too
        void set_viewport(VkCommandBuffer cmd, VkExtent2D view, u32 scale, i32 x, VkExtent2D size)
        {
            const VkViewport vp = {static_cast<f32>(x),
                                   0.0f,
                                   static_cast<f32>(view.width) / static_cast<f32>(scale),
                                   static_cast<f32>(view.height) / static_cast<f32>(scale),
                                   0.0f,
                                   1.0f};
            const VkRect2D scissor = {
                {x, 0},
                size
            };
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
        }

        VkExtent2D scaled(VkExtent2D e, u32 scale)
        { return {(e.width + scale - 1) / scale, (e.height + scale - 1) / scale}; }

        // a list's passes for its layers
        struct layer_pass_t
        {
            sprites_t sprites;
            graph::buffer_h predicate;
            pipelines::pipeline_h pipeline;
            VkExtent2D view{};
            graph::image_h depth;
            u32 layer = 0;
            // the piece it is of
            u32 piece = 0;
        };

        void draw_indirect(const graph::record_ctx_t& rc, const sprites_t& s, size_t offset, u32 index)
        {
            vkCmdDrawIndirect(rc.cmd, graph::buffer(*rc.graph, s.counters),
                              offset + VkDeviceSize(index) * 4 * sizeof(u32), 1, 0);
        }

        void record_front(const graph::record_ctx_t& rc, const void* data)
        {
            const layer_pass_t& p = *static_cast<const layer_pass_t*>(data);
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.sprites.view_hash))) { return; }
            const VkDeviceAddress params = upload(rc, p.sprites, {});
            const VkExtent2D tile = scaled(p.view, TAU_PARTICLE_FRONT_SCALE);
            regions::begin_if_seen(rc, p.predicate, p.sprites.region);
            for (u32 i = 0; i < static_cast<u32>(std::popcount(p.sprites.layered)); i++)
            {
                set_viewport(rc.cmd, p.view, TAU_PARTICLE_FRONT_SCALE, static_cast<i32>(i * tile.width), tile);
                pipelines::push(rc.cmd, {params, 0, i, 0});
                draw_indirect(rc, p.sprites, offsetof(gpu::ParticleCounters, front), i);
            }
            regions::end_if_seen(rc, p.sprites.region);
        }

        void record_half_depth(const graph::record_ctx_t& rc, const void* data)
        {
            const layer_pass_t& p = *static_cast<const layer_pass_t*>(data);
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.sprites.view_hash))) { return; }
            set_viewport(rc.cmd, p.view, 2, 0, rc.area.extent);
            pipelines::push(rc.cmd,
                            {upload(rc, p.sprites, p.depth), 0, static_cast<u32>(std::popcount(p.sprites.layered)), 0});
            regions::begin_if_seen(rc, p.predicate, p.sprites.region);
            vkCmdDraw(rc.cmd, 6, 1, 0, 0);
            regions::end_if_seen(rc, p.sprites.region);
        }

        void record_layer(const graph::record_ctx_t& rc, const void* data)
        {
            const layer_pass_t& p = *static_cast<const layer_pass_t*>(data);
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.sprites.view_hash))) { return; }
            set_viewport(rc.cmd, p.view, 2, 0, rc.area.extent);
            pipelines::push(rc.cmd, {upload(rc, p.sprites, p.sprites.half_depth), 0, 0, 0});
            regions::begin_if_seen(rc, p.predicate, p.sprites.region);
            draw_indirect(rc, p.sprites, offsetof(gpu::ParticleCounters, draws), 2 * p.piece);
            regions::end_if_seen(rc, p.sprites.region);
        }

        world_frame_t* frame_of(const world_t& world)
        {
            for (u32 i = 0; i < g_frame_count; i++)
            {
                if (g_frames[i].world == &world) { return &g_frames[i]; }
            }
            return nullptr;
        }

        graph::buffer_h import_page(graph::graph_t& g, const page_t& p)
        { return graph::import_buffer(g, "Particles", reinterpret_cast<VkBuffer>(p.buffer), page_bytes(p), p.address); }

        // by the views, which only read them
        void use_pages(graph::graph_t& g, graph::pass_h pass, const state_t& s, std::span<const u32> pages,
                       graph::access_e access)
        {
            for (const u32 i : pages) { graph::use(g, pass, import_page(g, s.pages[i]), access); }
        }

        const pixel_pipelines_t& draws_with(const world_frame_t& f)
        { return f.pixel ? tau::particles::detail::pixel_pipelines() : g_pipelines.draw; }

        // steps of Pixel may read the particle
        void use_own_pixels(graph::graph_t& g, graph::pass_h pass, const sprites_t& s)
        {
            const world_frame_t* f = frame_of(*s.world);
            if (!f->pixel) { return; }
            use_pages(g, pass, *world_access_t::particles(*s.world), f->pages, graph::access_e::STORAGE_READ);
        }

        // the ring as an emitter of this frame, its kernels; NONE: they are not there
        u32 add_emitter(const state_t& s, const ring_t& r)
        {
            known_t& k = know(r);
            if (k.kernels == NONE) { return NONE; }
            const plan_t& plan = tau::particles::detail::program(k.program).plan;
            const own_block_t* values = tau::particles::detail::block_of(s, r);
            const mat4 to_world = r.local ? r.to_world : mat4{};
            vec3 down = {0.0f, -1.0f, 0.0f};
            if (r.local) { down = transform_dir(transpose(r.to_world), down); }
            const f32 len = length(down);
            gpu::ParticleEmitterData e = {
                .to_world = to_mat3x4(to_world),
                .prev_to_world = to_mat3x4(r.local && r.carried ? r.drawn_to_world : to_world),
                .down = len > 1e-9f ? down * (1.0f / len) : vec3{0.0f, -1.0f, 0.0f},
                .params = values ? upload_block(values->block) : params_of(k),
                .slots = s.pages[r.page].address + VkDeviceSize(r.first) * sizeof(gpu::Particle),
                .field_count = g_field_count,
                .fields = g_fields,
                .inv_dt = s.owed_dt > 0.0 ? static_cast<f32>(1.0 / std::min(s.owed_dt, MAX_STEP)) : 0.0f,
                .lifetime = r.lifetime,
                .lifetime_random = r.lifetime_random,
            };
            if (r.light != particle_light_e::NONE) { e.flags |= TAU_PARTICLE_LIT; }
            if (r.light == particle_light_e::ROUND) { e.flags |= TAU_PARTICLE_ROUND; }
            // in no shader yet: as if it had none
            const u32 place = plan.pixel != 0 ? tau::particles::detail::pixel_place(plan.pixel) : NO_PLACE;
            if (place != NO_PLACE)
            {
                e.flags |= TAU_PARTICLE_PIXEL;
                e.pixel = place;
                e.pixel_params = e.params + plan.pixel_offset;
            }
            if (r.light == particle_light_e::ROUND && !r.full_resolution) { e.flags |= TAU_PARTICLE_HALF; }
            g_emitters.push_back(e);
            return k.kernels;
        }
    } // namespace

    void init()
    {
        g_pipelines.args = pipelines::find(ARGS_PATH, "cs_particle_args");
        g_pipelines.count = pipelines::find(SORT_PATH, "cs_sort_count");
        g_pipelines.scan = pipelines::find(SORT_PATH, "cs_sort_scan");
        g_pipelines.sums = pipelines::find(SORT_PATH, "cs_sort_sums");
        g_pipelines.scatter = pipelines::find(SORT_PATH, "cs_sort_scatter");
        g_pipelines.light = pipelines::find_family(LIGHT_PATH, "cs_particle_light", {"full"});
        g_pipelines.draw = {.over = pipelines::find(DRAW_PATH, tau::particles::detail::DRAW_OVER),
                            .masked = pipelines::find(DRAW_PATH, tau::particles::detail::DRAW_MASKED),
                            .front = pipelines::find(DRAW_PATH, tau::particles::detail::DRAW_FRONT)};
        g_pipelines.half_depth = pipelines::find(HALF_PATH, "fs_particle_half_depth");
        g_pipelines.over = pipelines::find(HALF_PATH, "fs_particle_over");
    }

    void shutdown()
    {
        g_pipelines = {};
        g_frames.clear();
        g_known.clear();
        g_kernels.clear();
        g_frame_count = 0;
        g_stats.clear();
        tau::particles::detail::clear_programs();
        tau::particles::detail::clear_pixels();
    }

    void begin_frame()
    {
        g_frame_count = 0;
        g_known.clear();
        g_kernels.clear();
    }

    bool create_page(page_t& page)
    {
        const VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = page_bytes(page),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

    void build(graph::graph_t& g, world_t& world, const update_desc_t& desc)
    {
        state_t* s = world_access_t::particles(world);
        if (!s) { return; }
        ZoneScopedN("Particles");
        g_emitters.clear();
        g_spawns.clear();
        g_moving.clear();
        g_seen.clear();
        g_clears.clear();

        if (g_frame_count == g_frames.size()) { g_frames.emplace_back(); }
        world_frame_t& f = g_frames[g_frame_count];
        f.world = &world;
        f.pages.clear();
        f.runs.clear();
        f.clear = {};
        f.update = {};
        f.time = static_cast<f32>(s->time);
        f.pixel = false;
        f.glows = false;
        f.half = false;
        f.ring_drawn.assign(s->rings.size(), false);
        if (desc.camera) { s->camera = desc.camera->position; }

        const std::span<const gpu::ForceField> fields = force_field_system::fields(world.registry);
        g_field_count = static_cast<u32>(fields.size());
        g_fields = fields.empty() || s->rings.empty() ? 0 : upload_frame_data(fields.data(), fields.size_bytes());
        g_emitter_of.assign(s->rings.size(), NONE);
        const bool moves = s->owed_dt > 0.0 || !s->births.empty();
        for (u32 i = 0; i < s->rings.size(); i++)
        {
            const ring_t& r = s->rings[i];
            // an emitter's index is 16 bits in a sprite
            if (!r.used || r.head == r.tail || g_emitters.size() > std::numeric_limits<u16>::max()) { continue; }
            const u32 kernels = add_emitter(*s, r);
            if (kernels == NONE) { continue; }
            const u32 emitter = static_cast<u32>(g_emitters.size() - 1);
            g_emitter_of[i] = emitter;
            f.ring_drawn[i] = true;
            f.pixel = f.pixel || (g_emitters.back().flags & TAU_PARTICLE_PIXEL) != 0;
            f.glows = f.glows || r.light == particle_light_e::NONE;
            f.half = f.half || (g_emitters.back().flags & TAU_PARTICLE_HALF) != 0;
            if (std::ranges::find(f.pages, r.page) == f.pages.end()) { f.pages.push_back(r.page); }
            add_groups(r, r.tail, r.head, kernels, emitter, TAU_PARTICLE_SPAWN_NONE, g_seen);
            if (r.started && !r.cleared)
            {
                const page_t& page = s->pages[r.page];
                const VkBuffer buffer = reinterpret_cast<VkBuffer>(page.buffer);
                g_clears.push_back({buffer, r.first * sizeof(gpu::Particle), r.capacity * sizeof(gpu::Particle)});
                g_clears.push_back({buffer, count_offset(page, r), sizeof(u32)});
            }
            const u64 drawn = std::clamp(r.drawn, r.tail, r.head);
            if (r.started ? moves : s->owed_dt > 0.0)
            {
                add_groups(r, r.tail, drawn, kernels, emitter, TAU_PARTICLE_SPAWN_NONE, g_moving);
            }
        }
        for (u32 i = 0; i < s->rings.size(); i++)
        {
            const ring_t& r = s->rings[i];
            if (r.starts.empty() || g_emitter_of[i] == NONE) { continue; }
            g_started.clear();
            for (const ring_t::start_t& start : r.starts)
            {
                const ring_t& to = s->rings[start.ring];
                if (g_emitter_of[start.ring] == NONE) { continue; }
                const page_t& page = s->pages[to.page];
                g_started.push_back({
                    .emitter = g_emitter_of[start.ring],
                    .step = start.step,
                    .on = start.on,
                    .capacity = to.capacity,
                    .burst = start.burst,
                    .rate = start.rate,
                    .head = page.address + count_offset(page, to),
                    .hits = start.hits,
                });
            }
            if (g_started.empty()) { continue; }
            gpu::ParticleEmitterData& e = g_emitters[g_emitter_of[i]];
            e.start_count = static_cast<u32>(g_started.size());
            e.starts = upload_frame_data(g_started.data(), g_started.size() * sizeof(gpu::ParticleStarted));
        }
        for (const birth_t& b : s->births)
        {
            const u32 emitter = g_emitter_of[b.ring];
            if (emitter == NONE) { continue; }
            const ring_t& r = s->rings[b.ring];
            // without its first ones when they died waiting: their slots are free again
            add_groups(r, std::max(b.first, r.tail), b.first + b.count, know(r).kernels, emitter,
                       static_cast<u32>(g_spawns.size()), g_moving);
            g_spawns.push_back({
                .to_space = to_mat3x4(b.to_space),
                .velocity = b.velocity,
                .scale = b.scale,
                .start = b.start,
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
        for (entry_t& e : g_seen) { e.level = 0; }
        f.groups = upload_groups(g_seen, &kernels_t::look, f.runs);
        g_pages.clear();
        for (const u32 i : f.pages) { g_pages.push_back(import_page(g, s->pages[i])); }
        const auto use_all = [&](graph::pass_h pass, graph::access_e access)
        {
            for (const graph::buffer_h page : g_pages) { graph::use(g, pass, page, access); }
        };
        if (!g_clears.empty())
        {
            f.clear = graph::add_pass(g, "ParticleClearRings", &record_clear_rings, update_t{},
                                      std::span<const clear_t>(g_clears));
            use_all(f.clear, graph::access_e::TRANSFER_DST);
        }
        if (g_moving.empty()) { return; }

        gpu::ParticleParams params = {
            .emitters = f.emitters,
            .groups = upload_groups(g_moving, &kernels_t::update, g_runs),
            .spawns =
                g_spawns.empty() ? 0 : upload_frame_data(g_spawns.data(), g_spawns.size() * sizeof(gpu::ParticleSpawn)),
            .dt = static_cast<f32>(std::min(s->owed_dt, MAX_STEP)),
            .time = f.time,
            .camera = s->camera,
        };
        f.update = graph::add_pass(g, "ParticleUpdate", &record_update,
                                   update_t{upload_frame_data(&params, sizeof(params)), desc.globals_offset},
                                   std::span<const run_t>(g_runs));
        use_all(f.update, graph::access_e::STORAGE_READ_WRITE);
        for (const graph::buffer_h h : {desc.tables.instances, desc.tables.parts, desc.tables.materials})
        {
            if (h.valid()) { graph::use(g, f.update, h, graph::access_e::STORAGE_READ); }
        }
    }

    void commit(const graph::graph_t& g, world_t& world)
    {
        state_t* s = world_access_t::particles(world);
        const world_frame_t* f = frame_of(world);
        if (!s) { return; }
        const auto failed = [&](graph::pass_h pass) { return pass.valid() && graph::failed(g, pass); };
        if (f && (failed(f->clear) || failed(f->update))) { return; }
        s->owed_dt = 0.0;
        if (!f) { return; }
        for (u32 i = 0; i < s->rings.size(); i++)
        {
            if (!f->ring_drawn[i]) { continue; }
            ring_t& r = s->rings[i];
            r.drawn = r.head;
            r.drawn_to_world = r.to_world;
            r.carried = true;
            r.cleared = true;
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
        const pixel_pipelines_t& with = draws_with(*f);
        const pipelines::pipeline_h draw = f->glows && aa::reads_coverage(t.view.aa_mode) ? with.masked : with.over;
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
        if (f->half && t.settings->graphics.particles.half_resolution && pipelines::get(with.front) != VK_NULL_HANDLE &&
            pipelines::get(g_pipelines.half_depth) != VK_NULL_HANDLE &&
            pipelines::get(g_pipelines.over) != VK_NULL_HANDLE && pipelines::get(with.over) != VK_NULL_HANDLE)
        {
            p.layered = layered_pieces(list.surfaces);
        }
        const u32 layers = static_cast<u32>(std::popcount(p.layered));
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

        sprites_t out = {.pipeline = draw,
                         .world = t.world,
                         .emitters = f->emitters,
                         .groups = f->groups,
                         .time = f->time,
                         .sprites = p.sprites,
                         .order = order,
                         .counters = p.counters,
                         .clip = list.clip,
                         .view_hash = list.view_hash,
                         .steady = t.view.aa_mode == aa_mode_e::SMAA_T2X,
                         .pieces = p.surface_count + 1,
                         .layered = p.layered,
                         .region = list.region};
        if (layers != 0)
        {
            const VkExtent2D view = graph::extent(g, t.scene_color);
            p.front_size = scaled(view, TAU_PARTICLE_FRONT_SCALE);
            const graph::pass_h pass = graph::add_pass(
                g, "ParticleFront", &record_front,
                layer_pass_t{.sprites = out, .predicate = p.predicate, .pipeline = with.front, .view = view});
            for (graph::image_h& image : p.front)
            {
                image = graph::create_image(g, "ParticleFront",
                                            {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                             .width = p.front_size.width * layers,
                                             .height = p.front_size.height});
                graph::use(g, pass, image, access_e::COLOR_WRITE, graph::load_e::CLEAR);
            }
            graph::use(g, pass, p.sprites, access_e::STORAGE_READ);
            graph::use(g, pass, order, access_e::STORAGE_READ);
            graph::use(g, pass, p.counters, access_e::STORAGE_READ);
            graph::use(g, pass, p.counters, access_e::INDIRECT);
            use_own_pixels(g, pass, out);
            conditional(pass);
        }

        const graph::pass_h light = graph::add_pass(g, "ParticleLight", &record_light, p);
        if (layers != 0)
        {
            for (const graph::image_h image : p.front) { graph::use(g, light, image, access_e::SAMPLED); }
        }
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
        view_stats.layers += layers;
        view_stats.world = tau::particles::stats(*t.world);
        t.covered = true;
        return out;
    }

    void add_layers(graph::graph_t& g, const frame::view_targets_t& t, sprites_t& s, graph::image_h depth)
    {
        using graph::access_e;
        if (s.layered == 0) { return; }
        const world_frame_t* f = frame_of(*t.world);
        const VkExtent2D view = graph::extent(g, t.scene_color);
        const VkExtent2D half = scaled(view, 2);
        const auto uses = [&](graph::pass_h pass)
        {
            graph::use(g, pass, s.counters, access_e::STORAGE_READ);
            if (s.region != 0) { graph::use(g, pass, t.regions.counts, access_e::CONDITIONAL); }
        };
        layer_pass_t p = {.predicate = s.region != 0 ? t.regions.counts : graph::buffer_h{},
                          .pipeline = g_pipelines.half_depth,
                          .view = view,
                          .depth = depth};
        s.half_depth = graph::create_image(
            g, "ParticleHalfDepth", {.format = graph::format(g, depth), .width = half.width, .height = half.height});
        p.sprites = s;
        // written over the layers' rectangle only, nothing is read past it
        const graph::pass_h down = graph::add_pass(g, "ParticleHalfDepth", &record_half_depth, p);
        graph::use(g, down, s.half_depth, access_e::DEPTH_WRITE, graph::load_e::CLEAR);
        graph::use(g, down, depth, access_e::SAMPLED, graph::load_e::LOAD, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        uses(down);

        p.pipeline = draws_with(*f).over;
        VkClearValue clear = {};
        clear.color.float32[3] = 1.0f;
        for (u32 piece = 0; piece < s.pieces; piece++)
        {
            if (((s.layered >> piece) & 1u) == 0) { continue; }
            s.layers[p.layer] = graph::create_image(
                g, "ParticleLayer",
                {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .width = half.width, .height = half.height, .clear = clear});
            p.sprites = s;
            p.piece = piece;
            const graph::pass_h pass = graph::add_pass(g, "ParticleLayer", &record_layer, p);
            graph::use(g, pass, s.layers[p.layer], access_e::COLOR_WRITE, graph::load_e::CLEAR);
            graph::use(g, pass, s.half_depth, access_e::DEPTH_READ);
            graph::use(g, pass, s.half_depth, access_e::SAMPLED, graph::load_e::LOAD,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            graph::use(g, pass, s.sprites, access_e::STORAGE_READ);
            graph::use(g, pass, s.order, access_e::STORAGE_READ);
            graph::use(g, pass, s.counters, access_e::INDIRECT);
            use_own_pixels(g, pass, s);
            uses(pass);
            p.layer++;
        }
    }

    void use(graph::graph_t& g, graph::pass_h pass, const sprites_t& s, graph::image_h depth)
    {
        using graph::access_e;
        graph::use(g, pass, depth, access_e::SAMPLED, graph::load_e::LOAD, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        graph::use(g, pass, s.sprites, access_e::STORAGE_READ);
        graph::use(g, pass, s.order, access_e::STORAGE_READ);
        graph::use(g, pass, s.counters, access_e::INDIRECT);
        use_own_pixels(g, pass, s);
        if (s.layered == 0) { return; }
        graph::use(g, pass, s.counters, access_e::STORAGE_READ);
        graph::use(g, pass, s.half_depth, access_e::SAMPLED, graph::load_e::LOAD,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        for (const graph::image_h layer : s.layers)
        {
            if (!layer.valid()) { continue; }
            graph::use(g, pass, layer, access_e::SAMPLED, graph::load_e::LOAD, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        }
    }

    VkDeviceAddress upload(const graph::record_ctx_t& rc, const sprites_t& s, graph::image_h depth)
    {
        gpu::ParticleDrawParams params = {
            .sprites = graph::address(*rc.graph, s.sprites),
            .order = graph::address(*rc.graph, s.order),
            .emitters = s.emitters,
            .counters = graph::address(*rc.graph, s.counters),
            .depth = graph::sampled_id(*rc.graph, depth),
            .steady = s.steady ? 1u : 0u,
            .half_depth = graph::sampled_id(*rc.graph, s.half_depth),
            .time = s.time,
            .clip = s.clip,
            .groups = s.groups,
        };
        for (u32 i = 0; i < TAU_PARTICLE_LAYERS; i++) { params.layers[i] = graph::sampled_id(*rc.graph, s.layers[i]); }
        return upload_frame_data(&params, sizeof(params));
    }

    void draw(const graph::record_ctx_t& rc, const sprites_t& s, VkDeviceAddress params, u32 piece)
    {
        const u32 globals = frame::view_globals_offset(s.view_hash);
        if (((s.layered >> piece) & 1u) != 0 && pipelines::bind(rc, g_pipelines.over, globals))
        {
            const u32 layer = static_cast<u32>(std::popcount(s.layered & ((1u << piece) - 1u)));
            pipelines::push(rc.cmd, {params, 0, layer, 0});
            draw_indirect(rc, s, offsetof(gpu::ParticleCounters, over), layer);
        }
        if (!pipelines::bind(rc, s.pipeline, globals)) { return; }
        pipelines::push(rc.cmd, {params, 0, 0, 0});
        draw_indirect(rc, s, offsetof(gpu::ParticleCounters, draws), 2 * piece + 1);
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const view_stats_t* v = g_stats.find(view_hash);
        if (!v || v->slots == 0) { return; }
        out.line("particles: {} alive{} in {} rings ({} playing), {} slots looked at{}{}, {:.1f} MB", v->world.alive,
                 v->world.started != 0 ? fmt::format(", room for {} they start", v->world.started) : std::string(),
                 v->world.rings, v->world.playing, v->slots,
                 v->regions != 0 ? fmt::format(", {} view regions drawing theirs", v->regions) : std::string(),
                 v->layers != 0 ? fmt::format(", {} layers at half resolution", v->layers) : std::string(),
                 static_cast<f64>(v->world.slots) * sizeof(gpu::Particle) / (1024.0 * 1024.0));
    }
} // namespace tau::renderer::particles
