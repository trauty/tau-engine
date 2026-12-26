#include "runner.h"

#include "tau-runner/alloc_count.h"
#include "tau/asset.h"
#include "tau/audio/audio.h"
#include "tau/components/camera.h"
#include "tau/components/skinning.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/cpu_timers.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/measure.h"
#include "tau/render/scene.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderdoc.h"
#include "tau/systems/camera.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/world.h"

#include <SDL3/SDL_timer.h>
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <format>
#include <fstream>
#include <string_view>
#include <vector>

namespace tau::runner
{
    namespace
    {
        // --timings: the scene's loads; NVIDIA's driver also tunes compute kernels for ~10 s after a start
        constexpr f64 TIMING_WARMUP_SECONDS = 3.0;
        // loads can start while the first frames draw, so idle has to hold a while
        constexpr u32 SETTLE_FRAMES = 10;

        enum class phase_e : u8
        {
            LOADING,
            RUNNING,
            WAIT_DUMP,
            DONE,
        };

        options_t opts;
        phase_e phase = phase_e::LOADING;
        u32 idle_frames = 0;
        u32 frame = 0;
        u64 run_start_ns = 0;
        bool capture_this_frame = false;
        renderer::readback_ticket_t ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t ldr_ticket = renderer::READBACK_NONE;
        VkFormat ldr_format = VK_FORMAT_UNDEFINED;
        bool hdr_written = false;
        bool ldr_written = false;

        // heap allocations per frame while the timers sum
        struct alloc_sums_t
        {
            alloc_count::counts_t last;
            alloc_count::counts_t sum;
            alloc_count::counts_t max;
            u32 frames = 0;
            bool on = false;
        };
        alloc_sums_t allocs;

        struct walk_t
        {
            ecs::entity_t camera = ecs::NULL_ENTITY;
            vec3 from_position;
            vec3 to_position;
            quat from_rotation;
            quat to_rotation;
            f32 time = 0.0f;
        };
        walk_t walk;
        // the HDR dump's (the render size) and the LDR dump's (the output's)
        VkExtent2D captured_extent = {};
        VkExtent2D ldr_extent = {};
        bool ok = true;

        // clip times when first seen, restored when the counted frames start: poses independent of the load's length
        struct clip_start_t
        {
            ecs::entity_t entity;
            f32 time;
        };
        std::vector<clip_start_t> clip_starts;

        void note_clip_starts(world_t& world)
        {
            for (auto [e, player] : world.registry.view<clip_player_t>().each())
            {
                const bool seen = std::any_of(clip_starts.begin(), clip_starts.end(),
                                              [e](const clip_start_t& c) { return c.entity == e; });
                if (!seen) { clip_starts.push_back({e, player.time}); }
            }
        }

        void restore_clip_starts(world_t& world)
        {
            for (const clip_start_t& c : clip_starts)
            {
                if (clip_player_t* player = world.registry.try_get<clip_player_t>(c.entity)) { player->time = c.time; }
            }
            clip_starts.clear();
        }

        template <typename T>
        bool parse_number(std::string_view text, T& out)
        {
            const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
            return ec == std::errc{} && end == text.data() + text.size();
        }

        f64 seconds_since(u64 start_ns) { return static_cast<f64>(SDL_GetTicksNS() - start_ns) * 1e-9; }

        // the last camera tagged name, NULL_ENTITY: none
        ecs::entity_t find_camera(world_t& world, std::string_view name)
        {
            ecs::entity_t found = ecs::NULL_ENTITY;
            for (auto [entity, camera, tag] : world.registry.view<camera_t, tag_t>().each())
            {
                if (tag.name == name) { found = entity; }
            }
            return found;
        }

        void record_dump(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const renderer::graph::image_h color = *static_cast<const renderer::graph::image_h*>(data);
            const VkRect2D rect = {
                {0, 0},
                captured_extent
            };
            ticket = renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, color),
                                               VK_IMAGE_ASPECT_COLOR_BIT, 8, rect);
        }

        // the main view's
        void build_dump_pass(renderer::graph::graph_t& g, const renderer::frame::world_targets_t&,
                             const renderer::frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!t.main || !capture_this_frame || opts.dump_hdr.empty() || !t.scene_color.valid()) { return; }

            captured_extent = t.view.extent;
            const renderer::graph::pass_h pass = renderer::graph::add_pass(
                g, "RunnerHdrDump", &record_dump, t.scene_color, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, t.scene_color, renderer::graph::access_e::TRANSFER_SRC);
        }

        void record_ldr(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const renderer::graph::image_h output = *static_cast<const renderer::graph::image_h*>(data);
            const VkRect2D rect = {
                {0, 0},
                ldr_extent
            };
            ldr_ticket = renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, output),
                                                   VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
        }

        // the main view's output after everything
        void build_ldr_pass(renderer::graph::graph_t& g, const renderer::frame::world_targets_t&,
                            const renderer::frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!t.main || !capture_this_frame || opts.dump_ldr.empty() || !t.final_output.valid()) { return; }

            ldr_extent = renderer::graph::extent(g, t.final_output);
            ldr_format = renderer::graph::format(g, t.final_output);
            const renderer::graph::pass_h pass = renderer::graph::add_pass(
                g, "RunnerLdrDump", &record_ldr, t.final_output, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, t.final_output, renderer::graph::access_e::TRANSFER_SRC);
        }

        bool write_dump(const std::vector<u8>& texels, const std::string& path, u32 texel_size, VkFormat format,
                        VkExtent2D extent)
        {
            const u32 header[4] = {extent.width, extent.height, texel_size, static_cast<u32>(format)};
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(header), sizeof(header));
            file.write(reinterpret_cast<const char*>(texels.data()), static_cast<std::streamsize>(texels.size()));
            if (!file)
            {
                TAU_LOG_ERROR("RUNNER", "Could not write {}", path);
                return false;
            }
            std::printf("runner: wrote %s (%ux%u, frame %u)\n", path.c_str(), extent.width, extent.height, frame);
            return true;
        }

        void print_timings()
        {
            const std::vector<renderer::gpu_timers::result_t> results = renderer::gpu_timers::results();
            std::printf("timing: render %ux%u, means over %u frames after a %.0f s warm-up\n",
                        renderer::frame::logical_extent().width, renderer::frame::logical_extent().height,
                        results.empty() ? 0u : results.front().frames, opts.timing_warmup);
            for (const renderer::gpu_timers::result_t& r : results)
            {
                std::printf("timing: %-40s %.3f ms\n", r.name.c_str(), r.mean_ms);
            }
            // a pass that ran on some frames only: its mean is over those
            const u32 total = results.empty() ? 0u : results.front().frames;
            for (const renderer::gpu_timers::result_t& r : results)
            {
                if (r.frames < total) { std::printf("timing frames: %-40s %u\n", r.name.c_str(), r.frames); }
            }

            std::printf("cpu: main thread per frame over %u frames, mean and max\n", cpu_timers::frames());
            for (const cpu_timers::result_t& r : cpu_timers::results())
            {
                std::printf("cpu: %-40s %.3f ms max %.3f ms\n", r.name, r.mean_ms, r.max_ms);
            }

            if (allocs.frames > 0)
            {
                const auto line = [](const char* name, u64 sum, u64 max)
                {
                    std::printf("alloc: %-40s %.1f max %llu\n", name, static_cast<f64>(sum) / allocs.frames,
                                static_cast<unsigned long long>(max));
                };
                std::printf("alloc: operator new per frame over %u frames, mean and max\n", allocs.frames);
                line("count", allocs.sum.all, allocs.max.all);
                line("main_thread", allocs.sum.own, allocs.max.own);
                line("bytes", allocs.sum.bytes, allocs.max.bytes);
            }
        }

        // once per frame, at its end
        void count_allocs()
        {
            const alloc_count::counts_t now = alloc_count::now();
            const alloc_count::counts_t delta = {
                .all = now.all - allocs.last.all,
                .bytes = now.bytes - allocs.last.bytes,
                .own = now.own - allocs.last.own,
            };
            allocs.last = now;
            if (!allocs.on) { return; }
            allocs.sum.all += delta.all;
            allocs.sum.bytes += delta.bytes;
            allocs.sum.own += delta.own;
            allocs.max.all = std::max(allocs.max.all, delta.all);
            allocs.max.bytes = std::max(allocs.max.bytes, delta.bytes);
            allocs.max.own = std::max(allocs.max.own, delta.own);
            allocs.frames++;
        }

        void print_shader_stats()
        {
            const std::vector<renderer::measure::shader_stats_t> rows =
                renderer::measure::shader_stats(opts.shader_stats_filter);
            std::printf("shader: %zu executables\n", rows.size());
            for (const renderer::measure::shader_stats_t& row : rows)
            {
                std::string stats;
                for (const renderer::measure::shader_stat_t& s : row.stats)
                {
                    stats += std::format("{}{}={}", stats.empty() ? "" : ", ", s.name, s.value);
                }
                std::printf("shader: %s | %s | %s\n", row.kernel.c_str(), row.executable.c_str(), stats.c_str());
            }
        }

        void print_memory_table()
        {
            std::vector<renderer::device::memory_row_t> categorised;
            renderer::device::memory_rows(categorised);
            // a row per group and kind, as the tools read it (a group in two categories: one row)
            std::vector<renderer::device::memory_row_t> rows;
            u64 total = 0;
            u32 count = 0;
            for (const renderer::device::memory_row_t& row : categorised)
            {
                total += row.bytes;
                count += row.count;
                const auto same = std::ranges::find_if(
                    rows, [&](const renderer::device::memory_row_t& r)
                    { return r.group == std::string_view(row.group) && r.kind == std::string_view(row.kind); });
                if (same == rows.end()) { rows.push_back(row); }
                else
                {
                    same->count += row.count;
                    same->bytes += row.bytes;
                }
            }
            std::ranges::stable_sort(rows, [](const renderer::device::memory_row_t& a,
                                              const renderer::device::memory_row_t& b) { return a.bytes > b.bytes; });
            constexpr f64 MB = 1024.0 * 1024.0;
            std::printf("memory table (%ux%u render): %.1f MB in %u allocations\n",
                        renderer::frame::logical_extent().width, renderer::frame::logical_extent().height,
                        static_cast<f64>(total) / MB, count);
            for (const renderer::device::memory_row_t& row : rows)
            {
                std::printf("%9.1f MB %5u x %-6s %s\n", static_cast<f64>(row.bytes) / MB, row.count, row.kind,
                            row.group);
            }
            // the table counts host memory too (the staging ring): the GPU's own heaps against the driver's budget
            const renderer::device::memory_totals_t t = renderer::device::memory_totals();
            std::printf(
                "device memory: %.1f MB held in device-local heaps, driver usage %.1f MB of a %.1f MB budget%s\n",
                static_cast<f64>(t.device_local_held) / MB, static_cast<f64>(t.device_usage) / MB,
                static_cast<f64>(t.device_budget) / MB, t.driver_budget ? "" : " (estimated: no memory budget)");
            std::fflush(stdout);
        }

        void finish()
        {
            if (opts.timings) { print_timings(); }
            // the steady state: load-time buffers freed, lazily made ones (probe cubes) there
            if (opts.memory_table) { print_memory_table(); }
            if (opts.shader_stats) { print_shader_stats(); }
            if (!stress::finish(engine::get_active_world())) { ok = false; }
            if (renderer::ctx.caps.validation)
            {
                const u32 errors = renderer::device::validation_errors();
                std::printf("validation errors: %u\n", errors);
                if (errors > 0) { ok = false; }
            }

            renderer::stats::sink_t lines;
            renderer::stats::write(renderer::frame::MAIN_VIEW, lines);
            std::fputs(lines.text.c_str(), stdout);

            const u32 late = renderer::pipelines::late_count();
            std::printf("late pipelines: %u\n", late);
            if (late > 0) { ok = false; }
            if (opts.capture_frame > 0)
            {
                const std::string capture = renderer::renderdoc::last_capture();
                std::printf("capture: %s\n", capture.empty() ? "none" : capture.c_str());
                if (capture.empty()) { ok = false; }
            }
            std::fflush(stdout);
            phase = phase_e::DONE;
            engine::exit();
        }

        bool start_walk(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            const ecs::entity_t to = find_camera(world, opts.walk_to);
            const entity_ref_t active = camera_system::active(world);
            if (to == ecs::NULL_ENTITY || !active)
            {
                TAU_LOG_ERROR("RUNNER", "--walk: no camera tagged '{}', or no active camera", opts.walk_to);
                return false;
            }
            walk.camera = active.id;
            const transform_t& a = reg.get<transform_t>(walk.camera);
            const transform_t& b = reg.get<transform_t>(to);
            walk.from_position = a.local_position;
            walk.from_rotation = a.local_rotation;
            walk.to_position = b.local_position;
            walk.to_rotation = b.local_rotation;
            walk.time = 0.0f;
            return true;
        }

        void step_walk(world_t& world, f32 dt)
        {
            if (walk.camera == ecs::NULL_ENTITY || !world.registry.valid(walk.camera)) { return; }
            const f32 u = std::min(walk.time / opts.walk_seconds, 1.0f);
            transform_t& t = world.registry.get<transform_t>(walk.camera);
            t.local_position = walk.from_position + (walk.to_position - walk.from_position) * u;
            t.local_rotation = slerp(walk.from_rotation, walk.to_rotation, u);
            walk.time += dt;
        }

        // --cross-links: the camera's move from before to after (its parent's space) through a link's surface, its
        // near plane reaching it inside the surface's extent: the camera carried by the link's through
        void cross_links(world_t& world, const entity_ref_t& camera, const vec3& before)
        {
            const renderer::render_scene_t* scene = renderer::scene::of(world);
            if (opts.cross_links == options_t::cross_e::OFF || !scene) { return; }
            ecs::registry_t& reg = world.registry;
            const ecs::entity_t parent = transform_system::parent(reg, camera.id);
            const mat4 parent_world =
                parent != ecs::NULL_ENTITY ? transform_system::shown_world_matrix(reg, parent) : mat4();
            transform_t& t = camera.get<transform_t>();
            const vec3 from = transform_point(parent_world, before);
            const vec3 to = transform_point(parent_world, t.local_position);
            const f32 near = camera.get<camera_t>().near_plane;
            for (const renderer::scene_view_link_t& l : scene->view_links)
            {
                const f32 d_from = dot(from - l.center, l.normal);
                const f32 d_to = dot(to - l.center, l.normal);
                if (d_from < near || d_to >= near) { continue; }
                const vec3 q = to - l.normal * d_to;
                i32 sides = 0;
                for (u32 k = 0; k < 4; k++)
                {
                    const vec3& a = l.corners[k];
                    const vec3& b = l.corners[(k + 1) % 4];
                    sides += dot(cross(b - a, q - a), l.normal) >= 0.0f ? 1 : -1;
                }
                if (sides != 4 && sides != -4) { continue; }
                const mat4 pose =
                    l.through * parent_world * trs(t.local_position, t.local_rotation, {1.0f, 1.0f, 1.0f});
                const mat4 local = inverse(parent_world) * pose;
                t.local_position = translation_of(local);
                t.local_rotation = rotation_of(local);
                if (opts.cross_links == options_t::cross_e::CARRY) { entity::teleport(world, camera.id, l.through); }
                TAU_LOG_INFO("RUNNER", "Frame {}: camera through view link {:#018x} ({})", frame, l.key,
                             opts.cross_links == options_t::cross_e::CARRY ? "carried" : "cut");
                return;
            }
        }

        void step_auto_camera(world_t& world)
        {
            if (opts.auto_move == 0.0f && opts.auto_turn == 0.0f) { return; }
            const entity_ref_t active = camera_system::active(world);
            if (!active) { return; }
            transform_t& t = active.get<transform_t>();
            const f32 dt =
                std::min(opts.camera_fps > 0.0f ? 1.0f / opts.camera_fps : static_cast<f32>(time::get_dt()), 0.1f);
            const vec3 before = t.local_position;
            t.local_position = t.local_position + forward(t.local_rotation) * (opts.auto_move * dt);
            t.local_rotation = angle_axis(-opts.auto_turn * dt, {0.0f, 1.0f, 0.0f}) * t.local_rotation;
            cross_links(world, active, before);
        }

        void before_frame()
        {
            if (opts.anim_time >= 0.0)
            {
                for (auto [e, player] : engine::get_active_world().registry.view<clip_player_t>().each())
                {
                    player.time = static_cast<f32>(opts.anim_time);
                    player.playing = false;
                }
            }

            if (opts.width > 0) { renderer::frame::submit_output_target("RunnerOutput"_h, {opts.width, opts.height}); }

            if (phase == phase_e::LOADING)
            {
                note_clip_starts(engine::get_active_world());
                // the BLASes too: rays see a part only once it has one
                idle_frames = assets::in_flight() == 0 && renderer::geometry::trace_queued() == 0 ? idle_frames + 1 : 0;
                if (idle_frames < SETTLE_FRAMES) { return; }

                phase = phase_e::RUNNING;
                // the counted frames do not depend on how long the load took
                renderer::measure::start();
                restore_clip_starts(engine::get_active_world());
                stress::start(engine::get_active_world(), opts.stress);
                if (!opts.walk_to.empty() && !start_walk(engine::get_active_world()))
                {
                    ok = false;
                    finish();
                    return;
                }
                run_start_ns = SDL_GetTicksNS();
                renderer::gpu_timers::enable(opts.timings);
            }

            if (phase == phase_e::RUNNING)
            {
                stress::step(engine::get_active_world(), static_cast<f32>(time::get_dt()));
                step_walk(engine::get_active_world(), static_cast<f32>(time::get_dt()));
                step_auto_camera(engine::get_active_world());
                if (opts.stability.frames > 0) { noise::before_frame(frame); }
            }

            if (phase == phase_e::RUNNING)
            {
                for (const preset_switch_t& s : opts.preset_switches)
                {
                    if (s.frame != frame) { continue; }
                    TAU_LOG_INFO("RUNNER", "Frame {}: preset '{}'", frame, s.preset);
                    ok = renderer::settings::select_preset(s.preset) && ok;
                }
            }

            if (phase == phase_e::RUNNING && frame + 1 == opts.capture_frame)
            {
                renderer::renderdoc::capture_next_frame();
            }

            capture_this_frame = phase == phase_e::RUNNING && (!opts.dump_hdr.empty() || !opts.dump_ldr.empty()) &&
                                 opts.frames > 0 && frame + 1 == opts.frames;

            if (phase == phase_e::RUNNING && opts.timings && seconds_since(run_start_ns) >= opts.timing_warmup)
            {
                renderer::gpu_timers::accumulate(true);
                cpu_timers::accumulate(true);
                allocs.on = alloc_count::counting();
            }
        }

        void after_frame()
        {
            if (opts.timings) { count_allocs(); }
            if (phase == phase_e::RUNNING && opts.stability.frames > 0)
            {
                frame++;
                // readbacks still in flight hold the exit a few frames
                const bool overrun = frame > noise::length() + 64;
                if (noise::after_frame(ok) || overrun)
                {
                    if (overrun) { TAU_LOG_ERROR("RUNNER", "--stability: readbacks never arrived"); }
                    ok = ok && !overrun;
                    finish();
                }
                return;
            }

            if (phase == phase_e::RUNNING)
            {
                frame++;
                if (capture_this_frame)
                {
                    capture_this_frame = false;
                    if ((!opts.dump_hdr.empty() && ticket == renderer::READBACK_NONE) ||
                        (!opts.dump_ldr.empty() && ldr_ticket == renderer::READBACK_NONE))
                    {
                        TAU_LOG_ERROR("RUNNER", "A readback was not recorded (no SceneColor / output this frame?)");
                        ok = false;
                        finish();
                        return;
                    }
                    phase = phase_e::WAIT_DUMP;
                }
                else if ((opts.frames > 0 && frame >= opts.frames) ||
                         (opts.quit_after > 0.0 && seconds_since(run_start_ns) >= opts.quit_after))
                {
                    finish();
                    return;
                }
            }

            if (phase == phase_e::WAIT_DUMP)
            {
                std::vector<u8> texels;
                if (!opts.dump_hdr.empty() && !hdr_written)
                {
                    if (!renderer::fetch_readback(ticket, texels)) { return; }
                    ok &= write_dump(texels, opts.dump_hdr + "_hdr.bin", 8, VK_FORMAT_R16G16B16A16_SFLOAT,
                                     captured_extent);
                    hdr_written = true;
                }
                if (!opts.dump_ldr.empty() && !ldr_written)
                {
                    if (!renderer::fetch_readback(ldr_ticket, texels)) { return; }
                    ok &= write_dump(texels, opts.dump_ldr + "_ldr.bin", 4, ldr_format, ldr_extent);
                    ldr_written = true;
                }
                finish();
            }
        }

        bool write_wav(const std::string& path, const std::vector<f32>& samples)
        {
            constexpr u32 CHANNELS = 2;
            constexpr u32 RATE = 48000;
            constexpr u32 FRAME_BYTES = CHANNELS * sizeof(f32);
            const u32 bytes = static_cast<u32>(samples.size() * sizeof(f32));
            struct header_t
            {
                char riff[4] = {'R', 'I', 'F', 'F'};
                u32 riff_size = 0;
                char wave[8] = {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '};
                u32 format_size = 16;
                // IEEE float
                u16 format = 3;
                u16 channels = CHANNELS;
                u32 rate = RATE;
                u32 byte_rate = RATE * FRAME_BYTES;
                u16 frame_bytes = FRAME_BYTES;
                u16 bits = 32;
                char data[4] = {'d', 'a', 't', 'a'};
                u32 data_size = 0;
            };
            static_assert(sizeof(header_t) == 44);
            header_t header;
            header.riff_size = sizeof(header_t) - 8 + bytes;
            header.data_size = bytes;
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(&header), sizeof(header));
            file.write(reinterpret_cast<const char*>(samples.data()), bytes);
            return static_cast<bool>(file);
        }

        // a flag's value: none (a switch), required (--flag=VALUE) or optional (--flag or --flag=VALUE)
        enum class value_e : u8
        {
            NONE,
            REQUIRED,
            OPTIONAL,
        };

        struct flag_t
        {
            std::string_view name;
            value_e value;
            // the value's placeholder in the usage line
            std::string_view help;
            // false: a bad value; an OPTIONAL flag without one gets ""
            bool (*take)(std::string_view v, options_t& o);
        };

        bool take_view(std::string_view v, options_t& o)
        {
            if (const auto view = renderer::frame::find_debug_view(v))
            {
                o.view = *view;
                o.has_view = true;
                return true;
            }
            std::string keys;
            for (const renderer::frame::debug_view_info_t& info : renderer::frame::DEBUG_VIEW_INFO)
            {
                keys += (keys.empty() ? "" : " ") + std::string(info.key);
            }
            TAU_LOG_ERROR("RUNNER", "--view: no view '{}' ({})", v, keys);
            return false;
        }

        // the runner's flags, in usage order (--preset and --set: settings::take_arg)
        constexpr flag_t FLAGS[] = {
            {"--scene", value_e::REQUIRED, "PATH",
             [](std::string_view v, options_t& o)
             {
                 o.scene = v;
                 return true;
             }},
            {"--camera", value_e::REQUIRED, "NAME",
             [](std::string_view v, options_t& o)
             {
                 o.camera = v;
                 return true;
             }},
            {"--walk", value_e::REQUIRED, "CAMERA,SECONDS",
             [](std::string_view v, options_t& o)
             {
                 const size_t comma = v.find(',');
                 if (comma == std::string_view::npos || !parse_number(v.substr(comma + 1), o.walk_seconds) ||
                     !(o.walk_seconds > 0.0f))
                 {
                     return false;
                 }
                 o.walk_to = v.substr(0, comma);
                 return true;
             }},
            {"--size", value_e::REQUIRED, "WxH",
             [](std::string_view v, options_t& o)
             {
                 const size_t x = v.find('x');
                 return x != std::string_view::npos && parse_number(v.substr(0, x), o.width) &&
                        parse_number(v.substr(x + 1), o.height) && o.width > 0 && o.height > 0;
             }},
            {"--frames", value_e::REQUIRED, "N",
             [](std::string_view v, options_t& o) { return parse_number(v, o.frames) && o.frames > 0; }},
            {"--fps", value_e::REQUIRED, "HZ",
             [](std::string_view v, options_t& o) { return parse_number(v, o.fps) && o.fps > 0.0f; }},
            {"--stability", value_e::REQUIRED, "N", [](std::string_view v, options_t& o)
             { return parse_number(v, o.stability.frames) && o.stability.frames > 0; }},
            {"--seed", value_e::REQUIRED, "N",
             [](std::string_view v, options_t& o) { return parse_number(v, o.measure.noise_seed); }},
            {"--auto-move", value_e::REQUIRED, "M_PER_S",
             [](std::string_view v, options_t& o) { return parse_number(v, o.auto_move); }},
            {"--auto-turn", value_e::REQUIRED, "RAD_PER_S",
             [](std::string_view v, options_t& o) { return parse_number(v, o.auto_turn); }},
            {"--cross-links", value_e::REQUIRED, "carry|cut",
             [](std::string_view v, options_t& o)
             {
                 o.cross_links = v == "carry" ? options_t::cross_e::CARRY
                                 : v == "cut" ? options_t::cross_e::CUT
                                              : options_t::cross_e::OFF;
                 return o.cross_links != options_t::cross_e::OFF;
             }},
            {"--camera-fps", value_e::REQUIRED, "HZ",
             [](std::string_view v, options_t& o) { return parse_number(v, o.camera_fps) && o.camera_fps >= 0.0f; }},
            {"--exposure-mult", value_e::REQUIRED, "X", [](std::string_view v, options_t& o)
             { return parse_number(v, o.measure.exposure_mult) && o.measure.exposure_mult > 0.0f; }},
            {"--dump-hdr", value_e::REQUIRED, "PREFIX",
             [](std::string_view v, options_t& o)
             {
                 o.dump_hdr = v;
                 return true;
             }},
            {"--dump-ldr", value_e::REQUIRED, "PREFIX",
             [](std::string_view v, options_t& o)
             {
                 o.dump_ldr = v;
                 return true;
             }},
            {"--view", value_e::REQUIRED, "KEY", &take_view},
            {"--timings", value_e::OPTIONAL, "WARMUP_SECONDS",
             [](std::string_view v, options_t& o)
             {
                 o.timings = true;
                 o.timing_warmup = TIMING_WARMUP_SECONDS;
                 return v.empty() || (parse_number(v, o.timing_warmup) && o.timing_warmup >= 0.0);
             }},
            // bare: every pipeline
            {"--shader-stats", value_e::OPTIONAL, "FILTER",
             [](std::string_view v, options_t& o)
             {
                 o.shader_stats = true;
                 o.shader_stats_filter = v;
                 return true;
             }},
            {"--memory-table", value_e::NONE, "",
             [](std::string_view, options_t& o)
             {
                 o.memory_table = true;
                 return true;
             }},
            {"--user-dir", value_e::REQUIRED, "PATH",
             [](std::string_view v, options_t& o)
             {
                 o.user_dir = v;
                 return !v.empty();
             }},
            {"--audio", value_e::REQUIRED, "PATH",
             [](std::string_view v, options_t& o)
             {
                 o.audio = v;
                 return !v.empty();
             }},
            {"--quit-after", value_e::REQUIRED, "SECONDS",
             [](std::string_view v, options_t& o) { return parse_number(v, o.quit_after) && o.quit_after > 0.0; }},
            {"--anim-time", value_e::REQUIRED, "SECONDS",
             [](std::string_view v, options_t& o) { return parse_number(v, o.anim_time) && o.anim_time >= 0.0; }},
            {"--churn", value_e::REQUIRED, "N",
             [](std::string_view v, options_t& o) { return parse_number(v, o.stress.churn) && o.stress.churn > 0; }},
            {"--movers", value_e::REQUIRED, "M[,AMPLITUDE]",
             [](std::string_view v, options_t& o)
             {
                 const size_t comma = v.find(',');
                 return parse_number(v.substr(0, comma), o.stress.movers) && o.stress.movers > 0 &&
                        (comma == std::string_view::npos ||
                         (parse_number(v.substr(comma + 1), o.stress.mover_amplitude) &&
                          o.stress.mover_amplitude > 0.0f));
             }},
            {"--animate-lights", value_e::NONE, "",
             [](std::string_view, options_t& o)
             {
                 o.stress.animate_lights = true;
                 return true;
             }},
            {"--dir-light-turn", value_e::REQUIRED, "DEG_PER_S[,START_DEG[,SECONDS]]",
             [](std::string_view v, options_t& o)
             {
                 o.stress.turn_dir_lights = true;
                 f32* const out[] = {&o.stress.dir_light_turn, &o.stress.dir_light_start, &o.stress.dir_light_seconds};
                 for (f32* f : out)
                 {
                     const size_t comma = v.find(',');
                     if (!parse_number(v.substr(0, comma), *f)) { return false; }
                     if (comma == std::string_view::npos) { return true; }
                     v.remove_prefix(comma + 1);
                 }
                 return false;
             }},
            {"--headless", value_e::NONE, "",
             [](std::string_view, options_t& o)
             {
                 o.headless = true;
                 return true;
             }},
            {"--validation", value_e::NONE, "",
             [](std::string_view, options_t& o)
             {
                 o.validation = true;
                 return true;
             }},
            {"--renderdoc", value_e::NONE, "",
             [](std::string_view, options_t& o)
             {
                 o.renderdoc = true;
                 return true;
             }},
            {"--capture-frame", value_e::REQUIRED, "N",
             [](std::string_view v, options_t& o) { return parse_number(v, o.capture_frame) && o.capture_frame > 0; }},
            {"--switch-preset", value_e::REQUIRED, "FRAME,NAME",
             [](std::string_view v, options_t& o)
             {
                 const size_t comma = v.find(',');
                 preset_switch_t s;
                 if (comma == std::string_view::npos || comma + 1 == v.size() ||
                     !parse_number(v.substr(0, comma), s.frame))
                 {
                     return false;
                 }
                 s.preset = v.substr(comma + 1);
                 o.preset_switches.push_back(std::move(s));
                 return true;
             }},
        };
    } // namespace

    bool parse(i32 argc, char** argv, i32 first, options_t& out)
    {
        // measurements compare unjittered images: anti-aliasing only when a --set asks for it (later overrides win)
        out.args.settings.overrides.push_back("aa.mode=OFF");
        for (i32 i = first; i < argc; i++)
        {
            if (engine::take_arg(argc, argv, i, out.args)) { continue; }

            const std::string_view arg = argv[i];
            const size_t eq = arg.find('=');
            const std::string_view key = arg.substr(0, eq);
            const bool has_value = eq != std::string_view::npos;
            const flag_t* flag = nullptr;
            for (const flag_t& f : FLAGS)
            {
                if (f.name == key) { flag = &f; }
            }
            const bool shape =
                flag && (flag->value == value_e::OPTIONAL || has_value == (flag->value != value_e::NONE));
            if (!shape || !flag->take(has_value ? arg.substr(eq + 1) : std::string_view{}, out))
            {
                TAU_LOG_ERROR("RUNNER", "Bad argument: {}", arg);
                return false;
            }
        }

        if ((!out.dump_hdr.empty() || !out.dump_ldr.empty()) && out.frames == 0)
        {
            TAU_LOG_ERROR("RUNNER", "--dump-hdr / --dump-ldr need --frames");
            return false;
        }
        const bool stability = out.stability.frames > 0;
        if (stability && (out.frames > 0 || out.quit_after > 0.0))
        {
            TAU_LOG_ERROR("RUNNER", "--stability sets the run's length: no --frames / --quit-after");
            return false;
        }
        if (out.headless && out.width == 0)
        {
            TAU_LOG_ERROR("RUNNER", "--headless needs --size");
            return false;
        }
        return true;
    }

    std::string usage()
    {
        std::string out;
        for (const flag_t& f : FLAGS)
        {
            out += out.empty() ? "[" : " [";
            out += f.name;
            if (f.value == value_e::REQUIRED) { out += "=" + std::string(f.help); }
            if (f.value == value_e::OPTIONAL) { out += "[=" + std::string(f.help) + "]"; }
            out += "]";
        }
        return out + " " + engine::args_usage();
    }

    bool select_camera(world_t& world, const std::string& name)
    {
        const ecs::entity_t found = find_camera(world, name);
        if (found == ecs::NULL_ENTITY)
        {
            TAU_LOG_ERROR("RUNNER", "No camera tagged '{}' in the scene", name);
            return false;
        }

        // above every other camera
        i32 top = 0;
        for (auto [entity, camera] : world.registry.view<camera_t>().each())
        {
            if (entity != found) { top = std::max(top, camera.priority); }
        }
        world.registry.get<camera_t>(found).priority = top + 1;
        return true;
    }

    void start(const options_t& options)
    {
        opts = options;
        // printed at the end
        renderer::stats::enable(true);
        if (opts.frames > 0 || opts.stability.frames > 0) { time::set_frame_step(1.0 / opts.fps); }
        if (opts.stability.frames > 0 && !noise::start(opts.stability)) { ok = false; }
        if (opts.capture_frame > 0 && !renderer::renderdoc::active())
        {
            TAU_LOG_ERROR("RUNNER", "--capture-frame needs RenderDoc: --renderdoc, or launch through RenderDoc");
            ok = false;
        }
        if (!opts.dump_hdr.empty())
        {
            renderer::frame::register_producer("RunnerHdrDump", renderer::FEATURE_ORDER_AFTER_POST - 1,
                                               &build_dump_pass);
        }
        if (!opts.dump_ldr.empty())
        {
            renderer::frame::register_producer("RunnerLdrDump", renderer::FEATURE_ORDER_UI + 10, &build_ldr_pass);
        }
        if (opts.has_view) { renderer::frame::set_view_debug_view(renderer::frame::MAIN_VIEW, opts.view); }
        if (opts.shader_stats && !renderer::ctx.caps.shader_stats)
        {
            TAU_LOG_ERROR("RUNNER", "--shader-stats: the GPU has no VK_KHR_pipeline_executable_properties");
            ok = false;
        }
        renderer::measure::set(opts.measure);
        if (!opts.audio.empty()) { audio::begin_capture(); }
        std::printf("runner: GPU %s%s%s%s\n", renderer::ctx.properties.deviceName,
                    renderer::ctx.caps.ray_query ? "" : " (software rays)",
                    renderer::ctx.caps.mesh_shader ? "" : " (vertex raster)",
                    renderer::ctx.caps.headless ? " (headless)" : "");

        engine::set_ui_callback(&before_frame);
        engine::set_post_render_callback(&after_frame);
    }

    void stop()
    {
        renderer::measure::set({});
        if (!opts.audio.empty() && !write_wav(opts.audio, audio::end_capture()))
        {
            TAU_LOG_ERROR("RUNNER", "Could not write {}", opts.audio);
            ok = false;
        }
    }

    bool succeeded() { return ok && phase == phase_e::DONE; }
} // namespace tau::runner
