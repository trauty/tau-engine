#include "reflection_probes.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/decals.h"
#include "tau/render/gi.h"
#include "tau/render/gi_screen.h"
#include "tau/render/hit_light.h"
#include "tau/render/light_grid.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::renderer::reflection_probes
{
    namespace
    {
        constexpr const char* PATH = "engine://assets/shaders/refl_probe.slang";
        constexpr const char* CUBE_NAME = "ReflProbeCube";
        constexpr const char* SH_NAME = "ReflProbeSH";
        constexpr const char* STAGE_NAME = "ReflProbeStage";
        constexpr u32_t FACES = 6;
        // the capture exposure's EV at most (either sign)
        constexpr i32 EV_LIMIT = 40;
        constexpr u64_t SH_BYTES = 3 * 16;

        pipelines::pipeline_h g_capture;
        pipelines::pipeline_h g_downsample;
        pipelines::pipeline_h g_sh;
        pipelines::pipeline_h g_prefilter;
        pipelines::pipeline_h g_grid;
        pipelines::pipeline_h g_view;

        // the pick order, highest first
        enum class state_e : u8_t
        {
            CURRENT,
            DIRTY,
            NEW,
        };

        // a probe's slot: its cube and SH keyed by the slot, kept while its entity lives
        struct slot_t
        {
            // render_scene_t::refl_probe_t's key, 0: free
            u64_t key = 0;
            mat4 box_to_world;
            vec3 capture;
            f32 fade = 0.0f;
            state_e state = state_e::NEW;
            // its cube and SH hold a capture
            bool ready = false;
            // the exposure they hold radiance x
            f32 exposure = 1.0f;
            // the frame its last capture finished
            u64_t captured = 0;
        };

        // the probe being captured, its faces over frames into the staging cube
        struct capture_t
        {
            u32_t slot = ~0u;
            u32_t next_face = 0;
            f32 exposure = 1.0f;
            f32 blend = 1.0f;
        };

        struct state_t
        {
            std::vector<slot_t> slots;
            capture_t capture;
            // what the slots were made for: another scene or a load starts them over
            u64_t generation = 0;
            bool active = false;
            u64_t light_key = 0;
            // the load fade-in's frames left and its length
            u32_t fade_in = 0;
            u32_t fade_len = 0;
            // frames since the last load or start, the one every probe was first ready in
            u32_t frame = 0;
            u32_t all_ready = ~0u;
        };

        // a ready probe this frame, in blend order
        struct ready_t
        {
            u32_t slot = 0;
            f32 volume = 0.0f;
            graph::image_h cube;
            graph::buffer_h sh;
        };

        // this frame's, for fill_globals and use
        struct frame_t
        {
            bool valid = false;
            vec3 center;
            u32_t flags = 0;
            f32 refit_max = 0.0f;
            f32 rough_max = 0.0f;
            std::vector<ready_t> ready;
            graph::buffer_h grid;
            // ReflProbeData's address once uploaded this frame
            u64_t address = 0;
        };

        struct pass_t
        {
            graph::image_h stage;
            graph::image_h cube;
            graph::buffer_h sh;
            frame::world_targets_t::lights_t lights;
            decals::view_t decals;
            vec3 capture;
            f32 exposure = 1.0f;
            f32 blend = 1.0f;
            f32 rescale = 1.0f;
            u32_t first_face = 0;
            u32_t faces = 0;
            u32_t shadowed_lights = 0;
            u32_t view_hash = 0;
            // cs_refl_probe_view
            graph::image_h depth;
            graph::image_h normal;
            graph::image_h material;
            graph::image_h out;
            frame::view_targets_t::gi_screen_t ambient;
            u32_t view = 0;
        };

        // this frame's capture steps and their passes, until commit
        struct step_passes_t
        {
            u32_t slot = 0;
            u32_t first_face = 0;
            bool finish = false;
            graph::pass_h capture;
            graph::pass_h filter;
            graph::pass_h prefilter;
        };

        state_t g_state;
        frame_t g_frame;
        std::vector<step_passes_t> g_steps;
        stats_t g_stats;
        // measure::start: the next build starts over
        bool g_restart = false;

        void release_slot(graph::graph_t& g, u32_t slot)
        {
            for (const char* name : {CUBE_NAME, SH_NAME})
            {
                if (graph::persistent_alive(g, name, slot)) { graph::release_persistent(g, name, slot); }
            }
        }

        void release_all(graph::graph_t& g)
        {
            for (u32_t i = 0; i < g_state.slots.size(); i++) { release_slot(g, i); }
            if (graph::persistent_alive(g, STAGE_NAME)) { graph::release_persistent(g, STAGE_NAME); }
            g_state.slots.clear();
            g_state.capture = {};
        }

        graph::image_h declare_cube(graph::graph_t& g, u32_t slot)
        {
            return graph::persistent_image(
                g, CUBE_NAME,
                {.format = VK_FORMAT_R32_UINT,
                 .width = TAU_REFL_PROBE_SIZE,
                 .height = TAU_REFL_PROBE_SIZE,
                 .mips = TAU_REFL_PROBE_MIPS,
                 .layers = FACES,
                 .cube = true,
                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 .sampled_alias = true},
                slot);
        }

        graph::buffer_h declare_sh(graph::graph_t& g, u32_t slot)
        { return graph::persistent_buffer(g, SH_NAME, {SH_BYTES}, slot); }

        // what the captures' hits see of the lighting and the classes: a change recaptures every probe
        u64_t light_key(const render_scene_t& scene, const view_settings_t& set)
        {
            const lighting_debug_t& l = set.debug.lighting;
            u64_t h = 0xcbf29ce484222325ull;
            const auto mix = [&h](const void* data, size_t size)
            {
                const u8_t* b = static_cast<const u8_t*>(data);
                for (size_t i = 0; i < size; i++) { h = (h ^ b[i]) * 0x100000001b3ull; }
            };
            const bool dir_light = scene.dir_light.valid && l.dir_light;
            mix(&dir_light, sizeof(dir_light));
            if (dir_light)
            {
                mix(&scene.dir_light.direction, sizeof(vec3));
                mix(&scene.dir_light.color, sizeof(vec3));
                mix(&scene.dir_light.shadows, sizeof(scene.dir_light.shadows));
            }
            mix(&scene.environment.sky_radiance, sizeof(vec3));
            mix(&scene.environment.sky_rotation, sizeof(f32));
            const u64_t sky = scene.environment.sky_texture.handle.guid;
            const u32_t derives = sky::stats().derives;
            mix(&sky, sizeof(sky));
            mix(&derives, sizeof(derives));
            mix(&l.local_lights, sizeof(l.local_lights));
            mix(&l.decal_lights, sizeof(l.decal_lights));
            mix(&set.graphics.lighting.ambient_scale, sizeof(set.graphics.lighting.ambient_scale));
            // the hits' ambient: the GI's probes or the sky
            const bool gi = gi::world_exposure() > 0.0f;
            mix(&gi, sizeof(gi));
            // a rebuilt capture or filter kernel (a class edit recooks the capture: the hits' shade())
            for (const pipelines::pipeline_h p : {g_capture, g_downsample, g_sh, g_prefilter})
            {
                const VkPipeline pipeline = pipelines::get(p);
                mix(&pipeline, sizeof(pipeline));
            }
            return h;
        }

        // the slots follow the scene's probes by key: a new one or a moved capture point captures again (a moved one
        // keeps its last capture until then); gone ones free their resources
        void sync_slots(graph::graph_t& g, const render_scene_t& scene)
        {
            std::vector<slot_t>& slots = g_state.slots;
            std::vector<u8_t> seen(slots.size(), 0);
            for (const render_scene_t::refl_probe_t& in : scene.refl_probes)
            {
                u32_t slot = ~0u;
                u32_t free = ~0u;
                for (u32_t i = 0; i < slots.size(); i++)
                {
                    if (slots[i].key == in.key && !seen[i]) { slot = i; }
                    if (slots[i].key == 0 && free == ~0u) { free = i; }
                }
                if (slot == ~0u)
                {
                    if (free == ~0u)
                    {
                        free = static_cast<u32_t>(slots.size());
                        slots.emplace_back();
                        seen.push_back(0);
                    }
                    slot = free;
                    slots[slot] = {};
                    slots[slot].key = in.key;
                    slots[slot].capture = in.capture;
                }
                seen[slot] = 1;
                slot_t& s = slots[slot];
                if (length(s.capture - in.capture) > 1e-4f)
                {
                    s.capture = in.capture;
                    // under capture: it starts over, replacing
                    if (g_state.capture.slot == slot) { g_state.capture = {slot, 0, g_state.capture.exposure, 1.0f}; }
                    else
                    {
                        s.state = state_e::NEW;
                    }
                }
                s.box_to_world = in.box_to_world;
                s.fade = in.fade;
            }
            for (u32_t i = 0; i < slots.size(); i++)
            {
                if (seen[i] || slots[i].key == 0) { continue; }
                slots[i] = {};
                release_slot(g, i);
                if (g_state.capture.slot == i) { g_state.capture = {}; }
            }
        }

        // the box and its fade band, world axes
        void probe_aabb(const slot_t& s, vec3& lo, vec3& hi)
        {
            const mat4& m = s.box_to_world;
            vec3 extent;
            for (int k = 0; k < 3; k++)
            {
                extent[k] = std::fabs(m[0][k]) + std::fabs(m[1][k]) + std::fabs(m[2][k]) + s.fade;
            }
            lo = m[3].xyz() - extent;
            hi = m[3].xyz() + extent;
        }

        f32 box_volume(const mat4& m)
        {
            const vec3 a = m[0].xyz();
            const vec3 b = m[1].xyz();
            const vec3 c = m[2].xyz();
            return std::fabs(dot(a, cross(b, c)));
        }

        // new before changed before (refresh) current, the stalest first
        u32_t next_probe(bool refresh)
        {
            u32_t best = ~0u;
            for (u32_t i = 0; i < g_state.slots.size(); i++)
            {
                const slot_t& s = g_state.slots[i];
                if (s.key == 0 || (s.state == state_e::CURRENT && !refresh)) { continue; }
                if (best == ~0u)
                {
                    best = i;
                    continue;
                }
                const slot_t& b = g_state.slots[best];
                if (s.state > b.state || (s.state == b.state && s.captured < b.captured)) { best = i; }
            }
            return best;
        }

        struct step_t
        {
            u32_t slot = 0;
            u32_t first_face = 0;
            u32_t faces = 0;
            bool finish = false;
            f32 exposure = 1.0f;
            f32 blend = 1.0f;
            f32 rescale = 1.0f;
        };

        void dispatch(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const gpu::ReflProbeParams& p,
                      u32_t view_hash, u32_t x, u32_t y, u32_t z)
        {
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, x, y, z);
        }

        constexpr u32_t groups(u32_t size) { return (size + TAU_REFL_PROBE_GROUP - 1) / TAU_REFL_PROBE_GROUP; }

        void record_capture(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::ReflProbeParams p = {
                .lights = light_grid::refs(g, d.lights),
                .decals = decals::refs(g, d.decals),
                .capture_pos = d.capture,
                .exposure = d.exposure,
                .face = d.first_face,
                .dst = graph::storage_id(g, d.stage, 0),
                .shadowed_lights = d.shadowed_lights,
            };
            dispatch(rc, g_capture, p, d.view_hash, groups(TAU_REFL_PROBE_SIZE), groups(TAU_REFL_PROBE_SIZE), d.faces);
        }

        // the staging chain, then its SH (each level from the one above it, a barrier between)
        void record_filter(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            for (u32_t mip = 1; mip < TAU_REFL_PROBE_STAGE_MIPS; mip++)
            {
                const gpu::ReflProbeParams p = {
                    .mip = mip,
                    .src = graph::storage_id(g, d.stage, mip - 1),
                    .dst = graph::storage_id(g, d.stage, mip),
                };
                dispatch(rc, g_downsample, p, d.view_hash, groups(TAU_REFL_PROBE_SIZE >> mip),
                         groups(TAU_REFL_PROBE_SIZE >> mip), FACES);
                graph::compute_barrier(rc.cmd);
            }
            const gpu::ReflProbeParams p = {
                .sh = graph::address(g, d.sh),
                .exposure = d.exposure,
                .src = graph::storage_id(g, d.stage, TAU_REFL_PROBE_SH_MIP),
                .blend = d.blend,
            };
            dispatch(rc, g_sh, p, d.view_hash, 1, 1, 1);
        }

        void record_prefilter(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            for (u32_t mip = 0; mip < TAU_REFL_PROBE_MIPS; mip++)
            {
                const gpu::ReflProbeParams p = {
                    .mip = mip,
                    .src = graph::sampled_id(g, d.stage),
                    .dst = graph::storage_id(g, d.cube, mip),
                    .blend = d.blend,
                    .rescale = d.rescale,
                    .samples = TAU_REFL_PROBE_SAMPLES,
                };
                dispatch(rc, g_prefilter, p, d.view_hash, groups(TAU_REFL_PROBE_SIZE >> mip),
                         groups(TAU_REFL_PROBE_SIZE >> mip), FACES);
            }
        }

        struct grid_pass_t
        {
            graph::buffer_h counters;
            u32_t view_hash = 0;
        };

        void record_grid(const graph::record_ctx_t& rc, const void* data)
        {
            const grid_pass_t& d = *static_cast<const grid_pass_t*>(data);
            const gpu::ReflProbeGridParams p = {.counters = graph::address(*rc.graph, d.counters)};
            if (!pipelines::bind(rc, g_grid, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            constexpr u32_t blocks = TAU_WORLD_GRID_DIM / TAU_WORLD_GRID_GROUP;
            vkCmdDispatch(rc.cmd, blocks, blocks, blocks * TAU_WORLD_GRID_CASCADES);
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkExtent2D extent = graph::extent(g, d.out);
            const gpu::ReflProbeParams p = {
                .view = d.view,
                .out = graph::storage_id(g, d.out),
                .depth = graph::sampled_id(g, d.depth),
                .normal = graph::storage_id(g, d.normal),
                .material = graph::storage_id(g, d.material),
                .ambient = gi_screen::ambient_refs(g, d.ambient),
            };
            dispatch(rc, g_view, p, d.view_hash, groups(extent.width), groups(extent.height), 1);
        }
    } // namespace

    void init()
    {
        g_capture = pipelines::find(PATH, "cs_probe_capture");
        g_downsample = pipelines::find(PATH, "cs_probe_downsample");
        g_sh = pipelines::find(PATH, "cs_probe_sh");
        g_prefilter = pipelines::find(PATH, "cs_probe_prefilter");
        g_grid = pipelines::find(PATH, "cs_probe_grid");
        g_view = pipelines::find(PATH, "cs_refl_probe_view");
    }

    void shutdown()
    {
        g_capture = {};
        g_downsample = {};
        g_sh = {};
        g_prefilter = {};
        g_grid = {};
        g_view = {};
        g_state = {};
        g_frame = {};
        g_steps.clear();
        g_stats = {};
        g_restart = false;
    }

    void restart() { g_restart = true; }

    void build(graph::graph_t& g, frame::world_targets_t& w, const frame::view_targets_t& main,
               const render_scene_t* scene, f32 exposure)
    {
        const vec3& center = main.view.position;
        using graph::access_e;
        g_frame = {};
        w.refl_probes = {};
        g_stats.active = false;
        g_stats.probes = 0;
        g_stats.ready = 0;
        g_stats.faces = 0;
        g_stats.finished = 0;
        world_grid::skip_stats(world_grid::grid_e::REFL_PROBES);
        const reflection_probe_settings_t& s = w.settings->graphics.probes;
        const reflection_probe_debug_t& debug = w.settings->debug.probes;
        if (!s.enabled || !scene)
        {
            // nothing kept
            if (g_state.active || !g_state.slots.empty()) { release_all(g); }
            g_state.active = false;
            return;
        }
        if (scene::tlas_address(*scene) == 0) { return; }
        ZoneScoped;

        // another scene, a load, probes back on or a measurement's start: everything starts over, inside a fade-in
        if (g_restart || !g_state.active || scene->generation != g_state.generation)
        {
            g_restart = false;
            release_all(g);
            g_state.active = true;
            g_state.generation = scene->generation;
            g_state.light_key = light_key(*scene, *w.settings);
            g_state.fade_len = g_state.fade_in = w.settings->graphics.gi.boost_frames;
            g_state.frame = 0;
            g_state.all_ready = ~0u;
            g_stats.starts++;
        }
        sync_slots(g, *scene);
        std::vector<slot_t>& slots = g_state.slots;
        capture_t& capture = g_state.capture;

        // their data lost meanwhile: captured again
        for (u32_t i = 0; i < slots.size(); i++)
        {
            slot_t& sl = slots[i];
            if (sl.key == 0 || !sl.ready) { continue; }
            if (!graph::persistent_alive(g, CUBE_NAME, i) || !graph::persistent_alive(g, SH_NAME, i))
            {
                sl.ready = false;
                sl.state = state_e::NEW;
            }
        }
        if (capture.slot != ~0u && !graph::persistent_alive(g, STAGE_NAME)) { capture.next_face = 0; }

        // changes: a light, directional light, sky or ambient edit everywhere, the scene's boxes locally (a capture
        // under way is already current: it captures again after)
        const u64_t key = light_key(*scene, *w.settings);
        const bool light_edit = key != g_state.light_key;
        g_state.light_key = key;
        for (slot_t& sl : slots)
        {
            if (sl.key == 0 || sl.state != state_e::CURRENT) { continue; }
            if (light_edit) { sl.state = state_e::DIRTY; }
            else
            {
                vec3 lo, hi;
                probe_aabb(sl, lo, hi);
                for (const render_scene_t::gi_change_t& c : scene->gi_changes)
                {
                    if (c.lo.x <= hi.x && c.hi.x >= lo.x && c.lo.y <= hi.y && c.hi.y >= lo.y && c.lo.z <= hi.z &&
                        c.hi.z >= lo.z)
                    {
                        sl.state = state_e::DIRTY;
                        break;
                    }
                }
            }
        }

        // a new capture's exposure: the GI's world exposure, else the view's nearest power of two
        f32 capture_exposure = gi::world_exposure();
        if (!(capture_exposure > 0.0f))
        {
            const f32 ev = std::log2(exposure);
            capture_exposure =
                std::isfinite(ev) ? std::ldexp(1.0f, std::clamp(static_cast<i32>(std::lround(ev)), -EV_LIMIT, EV_LIMIT))
                                  : 1.0f;
        }

        // the faces: inside the fade-in enough that every probe is ready by its end, refreshes replacing and easing
        // back to their blend
        u32_t budget = s.faces_per_frame;
        f32 refresh = s.refresh_blend;
        g_stats.fade_in = g_state.fade_in;
        if (g_state.fade_in > 0)
        {
            u32_t needed = capture.slot != ~0u ? FACES - capture.next_face : 0u;
            for (u32_t i = 0; i < slots.size(); i++)
            {
                if (slots[i].key != 0 && !slots[i].ready && i != capture.slot) { needed += FACES; }
            }
            budget = std::max(budget, (needed + g_state.fade_in - 1) / g_state.fade_in);
            const f32 ft = static_cast<f32>(g_state.fade_in) / static_cast<f32>(std::max(g_state.fade_len, 1u));
            if (refresh > 0.0f) { refresh += (1.0f - refresh) * ft; }
            g_state.fade_in--;
        }

        const u64_t now = frame::frame_number();
        std::vector<step_t> steps;
        while (budget > 0)
        {
            if (capture.slot == ~0u)
            {
                const u32_t pick = next_probe(refresh > 0.0f);
                if (pick == ~0u) { break; }
                slot_t& sl = slots[pick];
                // a refresh blends into the last capture, a new or changed probe replaces it
                capture = {.slot = pick,
                           .next_face = 0,
                           .exposure = capture_exposure,
                           .blend = sl.ready && sl.state == state_e::CURRENT ? refresh : 1.0f};
                sl.state = state_e::CURRENT;
            }
            slot_t& sl = slots[capture.slot];
            step_t step = {.slot = capture.slot,
                           .first_face = capture.next_face,
                           .faces = std::min(budget, FACES - capture.next_face),
                           .exposure = capture.exposure};
            capture.next_face += step.faces;
            budget -= step.faces;
            g_stats.faces += step.faces;
            if (capture.next_face == FACES)
            {
                step.finish = true;
                step.blend = sl.ready ? capture.blend : 1.0f;
                step.rescale = sl.ready ? capture.exposure / sl.exposure : 1.0f;
                sl.ready = true;
                sl.exposure = capture.exposure;
                sl.captured = now;
                capture = {};
                g_stats.finished++;
                g_stats.captures++;
            }
            steps.push_back(step);
        }

        // this frame's resources: every ready probe's, the staging cube while captures run
        std::vector<graph::image_h> cubes(slots.size());
        std::vector<graph::buffer_h> shs(slots.size());
        u32_t live = 0;
        for (u32_t i = 0; i < slots.size(); i++)
        {
            if (slots[i].key == 0) { continue; }
            live++;
            if (!slots[i].ready) { continue; }
            cubes[i] = declare_cube(g, i);
            shs[i] = declare_sh(g, i);
        }
        graph::image_h stage;
        if (!steps.empty() || capture.slot != ~0u)
        {
            stage = graph::persistent_image(g, STAGE_NAME,
                                            {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                             .width = TAU_REFL_PROBE_SIZE,
                                             .height = TAU_REFL_PROBE_SIZE,
                                             .mips = TAU_REFL_PROBE_STAGE_MIPS,
                                             .layers = FACES,
                                             .cube = true,
                                             .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        }

        const u32_t view_hash = w.main_view;
        for (const step_t& step : steps)
        {
            const slot_t& sl = slots[step.slot];
            pass_t d = {
                .stage = stage,
                .cube = cubes[step.slot],
                .sh = shs[step.slot],
                .lights = w.lights,
                .decals = main.decals,
                .capture = sl.capture,
                .exposure = step.exposure,
                .blend = step.blend,
                .rescale = step.rescale,
                .first_face = step.first_face,
                .faces = step.faces,
                .shadowed_lights = w.settings->graphics.gi.cache_shadowed_lights,
                .view_hash = view_hash,
            };
            // nothing may read them this frame: never culled
            step_passes_t& sp = g_steps.emplace_back();
            sp.slot = step.slot;
            sp.first_face = step.first_face;
            sp.finish = step.finish;
            sp.capture = graph::add_pass(g, "ReflProbeCapture", &record_capture, d, graph::PASS_SIDE_EFFECT);
            graph::use(g, sp.capture, stage, access_e::STORAGE_WRITE);
            hit_light::use(g, sp.capture, w, main);
            if (!step.finish) { continue; }
            sp.filter = graph::add_pass(g, "ReflProbeFilter", &record_filter, d, graph::PASS_SIDE_EFFECT);
            graph::use(g, sp.filter, stage, access_e::STORAGE_READ_WRITE);
            graph::use(g, sp.filter, d.sh, access_e::STORAGE_READ_WRITE);
            sp.prefilter = graph::add_pass(g, "ReflProbePrefilter", &record_prefilter, d, graph::PASS_SIDE_EFFECT);
            graph::use(g, sp.prefilter, stage, access_e::SAMPLED);
            graph::use(g, sp.prefilter, d.cube, access_e::STORAGE_READ_WRITE);
        }

        // the ready probes, the smallest box first, binned
        std::vector<ready_t> ready;
        for (u32_t i = 0; i < slots.size(); i++)
        {
            if (slots[i].key == 0 || !slots[i].ready) { continue; }
            ready.push_back({i, box_volume(slots[i].box_to_world), cubes[i], shs[i]});
        }
        std::stable_sort(ready.begin(), ready.end(),
                         [](const ready_t& a, const ready_t& b) { return a.volume < b.volume; });
        g_stats.active = true;
        g_stats.probes = live;
        g_stats.ready = static_cast<u32_t>(ready.size());
        g_stats.frame = g_state.frame;
        if (g_state.all_ready == ~0u && live > 0 && ready.size() == live) { g_state.all_ready = g_state.frame; }
        g_stats.all_ready = g_state.all_ready;
        g_state.frame++;
        if (ready.empty()) { return; }

        g_frame = {
            .valid = true,
            .center = center,
            .flags = TAU_REFL_PROBE_ON | (debug.refit ? TAU_REFL_PROBE_REFIT : 0u) |
                     (debug.box ? TAU_REFL_PROBE_BOX : 0u) | (debug.specular_occlusion ? 0u : TAU_REFL_PROBE_NO_SO),
            .refit_max = s.refit_max,
            .rough_max = s.rough_max,
            .ready = std::move(ready),
            .grid = graph::create_buffer(g, "ReflProbeGrid", {world_grid::bytes(TAU_REFL_PROBE_GRID_CELL_WORDS)}),
        };
        const graph::buffer_h counters = world_grid::begin_stats(g, world_grid::grid_e::REFL_PROBES);
        const graph::pass_h pass = graph::add_pass(g, "ReflProbeGrid", &record_grid, grid_pass_t{counters, view_hash});
        graph::use(g, pass, g_frame.grid, access_e::STORAGE_WRITE);
        graph::use(g, pass, counters, access_e::STORAGE_READ_WRITE);
        world_grid::end_stats(g, world_grid::grid_e::REFL_PROBES, counters);
        w.refl_probes = {.grid = g_frame.grid, .count = static_cast<u32_t>(g_frame.ready.size())};
    }

    void commit(const graph::graph_t& g)
    {
        for (const step_passes_t& sp : g_steps)
        {
            if (sp.slot >= g_state.slots.size()) { continue; }
            slot_t& sl = g_state.slots[sp.slot];
            capture_t& capture = g_state.capture;
            if (!sp.finish)
            {
                // its faces again
                if (graph::failed(g, sp.capture) && capture.slot == sp.slot)
                {
                    capture.next_face = std::min(capture.next_face, sp.first_face);
                }
                continue;
            }
            // a cube or SH maybe half written: captured anew, replacing
            if (graph::failed(g, sp.capture) || graph::failed(g, sp.filter) || graph::failed(g, sp.prefilter))
            {
                sl.ready = false;
                sl.state = state_e::NEW;
            }
        }
        g_steps.clear();
    }

    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals)
    {
        // the grid's build reads the table; cubes and SH no needed pass samples (the path traced view): 0
        if (!g_frame.valid || w.refl_probes.count == 0 || !graph::realized(g, g_frame.grid)) { return; }
        if (g_frame.address == 0)
        {
            std::vector<gpu::ReflProbe> records;
            records.reserve(g_frame.ready.size());
            for (const ready_t& r : g_frame.ready)
            {
                const slot_t& sl = g_state.slots[r.slot];
                const mat4& m = sl.box_to_world;
                const mat4 to_box = inverse(m);
                gpu::ReflProbe p = {};
                for (int row = 0; row < 3; row++)
                {
                    p.world_to_box[row] = {to_box[0][row], to_box[1][row], to_box[2][row], to_box[3][row]};
                }
                p.capture_pos = sl.capture;
                p.fade = sl.fade;
                p.half_size = {length(m[0].xyz()), length(m[1].xyz()), length(m[2].xyz())};
                p.inv_exposure = 1.0f / sl.exposure;
                vec3 lo, hi;
                probe_aabb(sl, lo, hi);
                p.aabb_lo = lo;
                p.aabb_hi = hi;
                p.cube = graph::realized(g, r.cube) ? graph::sampled_id(g, r.cube) : 0u;
                p.sh = graph::realized(g, r.sh) ? graph::address(g, r.sh) : 0u;
                records.push_back(p);
            }
            gpu::ReflProbeData d = {
                .probes = upload_frame_buffer(records.data(), records.size() * sizeof(gpu::ReflProbe)).address,
                .grid = graph::address(g, g_frame.grid),
                .center = g_frame.center,
                .count = static_cast<u32_t>(records.size()),
                .flags = g_frame.flags,
                .refit_max = g_frame.refit_max,
                .rough_max = g_frame.rough_max,
            };
            g_frame.address = upload_frame_buffer(&d, sizeof(d)).address;
        }
        globals.refl_probes = g_frame.address;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w)
    {
        if (!g_frame.valid || w.refl_probes.count == 0) { return; }
        graph::use(g, pass, g_frame.grid, graph::access_e::STORAGE_READ);
        for (const ready_t& r : g_frame.ready)
        {
            graph::use(g, pass, r.cube, graph::access_e::SAMPLED);
            graph::use(g, pass, r.sh, graph::access_e::STORAGE_READ);
        }
    }

    namespace
    {
        bool is_view(frame::debug_view_e view) { return view == frame::debug_view_e::REFLECTION_PROBES; }
    } // namespace

    void view(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const u32_t view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        using graph::access_e;
        if (!is_view(view) || !t.scene_color.valid()) { return; }
        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const graph::image_h color =
            graph::create_image(g, "ReflProbeView",
                                {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                 .width = extent.width,
                                 .height = extent.height,
                                 .clear = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
                                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
        t.scene_color = color;
        // nothing drawn: black
        if (!t.gbuffer.normal.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "ReflProbeViewClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, color, access_e::COLOR_WRITE, graph::load_e::CLEAR);
            return;
        }
        const pass_t d = {
            .view_hash = view_hash,
            .depth = t.scene_depth,
            .normal = t.gbuffer.normal,
            .material = t.gbuffer.material,
            .out = color,
            .ambient = t.gi_screen,
            .view = static_cast<u32_t>(view),
        };
        const graph::pass_h pass = graph::add_pass(g, "ReflProbeView", &record_view, d);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
        graph::use(g, pass, t.gbuffer.material, access_e::STORAGE_READ);
        graph::use(g, pass, color, access_e::STORAGE_WRITE);
        // the refit's ambient
        gi_screen::use_lit(g, pass, t);
        gi::use(g, pass, w);
        sky::use(g, pass, w.sky);
        use(g, pass, w);
    }

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::reflection_probes
