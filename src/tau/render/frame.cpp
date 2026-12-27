#include "frame.h"

#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/texture.h"
#include "tau/components/camera.h"
#include "tau/components/transform.h"
#include "tau/containers/flat_map.h"
#include "tau/cpu_timers.h"
#include "tau/ecs.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/memory/arena_function.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/profiling.h"
#include "tau/render/decals.h"
#include "tau/render/dir_light_shadow_filter.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_occlusion.h"
#include "tau/render/gi_screen.h"
#include "tau/render/history.h"
#include "tau/render/hiz.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/lighting.h"
#include "tau/render/materials.h"
#include "tau/render/measure.h"
#include "tau/render/noise.h"
#include "tau/render/outline.h"
#include "tau/render/overlay.h"
#include "tau/render/particles.h"
#include "tau/render/path_trace.h"
#include "tau/render/post.h"
#include "tau/render/post/aa.h"
#include "tau/render/post/exposure.h"
#include "tau/render/post/profile_blend.h"
#include "tau/render/post/smaa.h"
#include "tau/render/post/taa.h"
#include "tau/render/ray_view.h"
#include "tau/render/rebase.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/reflections.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/skinning.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/sway.h"
#include "tau/render/table.h"
#include "tau/render/transparency.h"
#include "tau/render/ui_pass.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/renderdoc.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/submit.h"
#include "tau/rhi/swapchain.h"
#include "tau/systems/camera.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/window.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

#ifdef TAU_ENABLE_PROFILING
    #include <tracy/TracyVulkan.hpp>
#endif

namespace tau::renderer::frame
{
    namespace
    {
        struct producer_t
        {
            u32 name_hash;
            const char* name;
            i32 order;
            producer_fn_t fn;
        };

        struct frame_producer_t
        {
            u32 name_hash;
            const char* name;
            i32 order;
            frame_producer_fn_t fn;
        };

        std::vector<producer_t> g_producers;
        std::vector<frame_producer_t> g_frame_producers;
        graph::graph_cache_t* g_cache = nullptr;
        // the world's GPU updates (tables, skinning, acceleration structures), compiled and executed before the view
        // graph, so a view that fails leaves them done and the view reads them as committed
        graph::graph_t g_world_graph;
        graph::graph_t g_graph;
        bool g_failed_reported = false;
        // the output before anything is drawn, and a frame that did not compile
        constexpr VkClearValue OUTPUT_CLEAR = {.color = {{0.01f, 0.01f, 0.01f, 1.0f}}};
        flat_map_t<u32> g_output_texture_ids;

        // render() swaps buffers with the submit side, a moved from vector keeps no capacity
        struct pending_view_t
        {
            u32 name_hash = 0;
            view_desc_t desc;
            u64 camera_key = 0;
        };
        std::vector<pending_view_t> submitted_views;
        std::vector<pending_view_t> pending_views;
        // this frame's views, the main view first, then the frame's world's, then other worlds'; the output each is
        // drawn into, its settings and its world (same index)
        std::vector<render_view_t> frame_views;
        std::vector<output_target_t> view_outputs;
        std::vector<view_settings_t> view_settings;
        std::vector<world_t*> view_worlds;
        // frame_views[0] is the main view (the frame's world has a view)
        bool g_has_main = false;
        bool g_main_world_reported = false;
        // the settings of a frame without a main view (FULL)
        view_settings_t g_world_settings;
        std::vector<output_target_t> submitted_outputs;
        std::vector<output_target_t> frame_outputs;
        bool g_unshown_reported = false;
        bool g_output_taken_reported = false;
        bool g_slots_reported = false;
        flat_map_t<debug_view_e> view_debug_views;
        flat_map_t<view_level_e> view_levels;
        // what a view's last frame left: its globals' camera, whether its SceneColor held the lit image (a debug view
        // draws over it)
        struct prev_view_t
        {
            bool valid = false;
            mat4 view_proj;
            vec2 jitter;
            vec3 position;
            bool scene_lit = false;
        };
        history::view_map_t<prev_view_t> g_prev_views;
        // rebase_view's for the next render; this frame's
        flat_map_t<mat4> g_rebase_requests;
        flat_map_t<mat4> g_rebases;
        flat_map_t<bool> view_post_processing;
        flat_map_t<bool> view_uis;

        VkExtent2D g_logical_extent = {0, 0};

        // the window's; none headless
        swapchain::swapchain_t g_swapchain;
        bool image_acquired = false;
        u32 acquired_index = 0;
        bool g_acquire_failed_reported = false;
        // frames after a resize that take their image after the events: each step draws at its new size instead of
        // presenting one taken at the old (stretched by Wayland, cut on X11); the early acquire's latency otherwise
        constexpr u32 LATE_ACQUIRE_FRAMES = 30;
        u32 g_late_acquire = 0;

        // a settings change frees what the old settings needed once they hold still: memory as at a start with them
        constexpr u32 TRIM_QUIET_FRAMES = 8;
        // 0: no frame yet (the first frame's settings are a start's)
        u32 g_settings_version = 0;
        u32 g_trim_countdown = 0;

        void trim_after_settings_change()
        {
            const u32 version = settings::version();
            if (version != g_settings_version)
            {
                g_trim_countdown = g_settings_version != 0 ? TRIM_QUIET_FRAMES : 0;
                g_settings_version = version;
                return;
            }
            if (g_trim_countdown > 0 && --g_trim_countdown == 0) { graph::trim(g_cache, TRIM_QUIET_FRAMES); }
        }

        // per view globals: GLOBALS_SLOTS per frame in flight, the last the frame's world's while no view shows it
        constexpr u32 WORLD_SLOT = MAX_VIEWS_PER_FRAME;
        constexpr u32 GLOBALS_SLOTS = MAX_VIEWS_PER_FRAME + 1;
        u32 g_globals_stride = 0;
        // frames rendered, for the views' history
        u64 g_frame_number = 0;
        u32 g_noise_frame = 0;
        // measure's seed: the screen noise offset in time
        u32 noise_offset() { return measure::get().noise_seed * 1031u; }
        f32 g_dt_smooth = 0.0f;
        VkBuffer g_globals_buffer = VK_NULL_HANDLE;
        VmaAllocation g_globals_alloc = VK_NULL_HANDLE;
        u8* g_globals_mapped = nullptr;
        flat_map_t<u32> g_view_offsets[MAX_FRAMES_IN_FLIGHT];
        // jittered or upscaled views' copies for overlays (find_overlay_globals_offset): slots after the views'
        flat_map_t<u32> g_overlay_offsets[MAX_FRAMES_IN_FLIGHT];
        mat4 g_pre_rotation = {};

        fallbacks_t g_fallbacks;

        // the acquired swapchain image; null when headless
        struct inputs_t
        {
            VkImage swapchain = VK_NULL_HANDLE;
            VkImageView swapchain_view = VK_NULL_HANDLE;
            // its UNORM view for the UI, null without one
            VkImageView swapchain_gamma_view = VK_NULL_HANDLE;
        };

#ifdef TAU_ENABLE_PROFILING
        TracyVkCtx tracy_vk_ctx = nullptr;
#endif

        void build_swapchain()
        {
            const tau::window::extent_t size = tau::window::pixel_size();
            swapchain::build(g_swapchain,
                             {static_cast<u32>(std::max(size.width, 0)), static_cast<u32>(std::max(size.height, 0))});
        }

        // the swapchain and its retired ones go before their surface; the next acquire builds a new one
        void replace_surface()
        {
            swapchain::destroy(g_swapchain);
            g_swapchain.surface = recreate_surface() ? ctx.surface : VK_NULL_HANDLE;
        }

        // false: no image this tick
        bool acquire(u32* image_index)
        {
            if (g_swapchain.handle == VK_NULL_HANDLE && !ctx.caps.headless)
            {
                g_swapchain.rebuild = true;
                return false;
            }

            frame_slot_t& slot = ctx.frames[ctx.cur_frame];
            wait_for_frame();

            if (ctx.caps.headless) { *image_index = 0; }
            else
            {
                // SUBOPTIMAL acquired the image: render and present it, rebuild after
                const VkResult res = swapchain::acquire(g_swapchain, slot.acquire_semaphore, image_index);
                if (res == VK_ERROR_OUT_OF_DATE_KHR) { return false; }
                if (res == VK_ERROR_SURFACE_LOST_KHR)
                {
                    replace_surface();
                    return false;
                }
                if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR)
                {
                    if (!g_acquire_failed_reported)
                    {
                        TAU_LOG_ERROR("RENDERER", "Swapchain acquire failed: {}", result_name(res));
                        g_acquire_failed_reported = true;
                    }
                    return false;
                }
            }

            vkResetCommandPool(ctx.device, slot.command_pool, 0);
            slot.allocator.reset();
            return true;
        }

        // the signalled timeline value is what the slot's next wait_for_frame() waits on
        void submit_and_present(VkCommandBuffer cmd, frame_slot_t& frame_data, u32 image_index)
        {
            const u64 value = ctx.timeline_value.load() + 1;
            ctx.timeline_value.store(value, std::memory_order_release);
            submit::graphics({
                .cmd = cmd,
                .prologue = frame_data.prologue,
                .wait = ctx.caps.headless ? VK_NULL_HANDLE : frame_data.acquire_semaphore,
                .wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .signal = ctx.caps.headless ? VK_NULL_HANDLE : g_swapchain.release_semaphores[image_index],
                .render_value = value,
            });
            frame_data.target_timeline_value = value;
            if (ctx.caps.headless) { return; }

            if (swapchain::present(g_swapchain, image_index) == VK_ERROR_SURFACE_LOST_KHR) { replace_surface(); }
        }

        u32 view_globals_offset_at(u32 view_index)
        { return (ctx.cur_frame * GLOBALS_SLOTS + view_index) * g_globals_stride; }

        gpu::GlobalData* view_globals(u32 view_index)
        { return reinterpret_cast<gpu::GlobalData*>(g_globals_mapped + view_globals_offset_at(view_index)); }

#define TAU_DEBUG_VIEW_CHECK(name, value, label, key, kind, output) static_assert(TAU_DEBUG_VIEW_##name == value);
        TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_CHECK)
#undef TAU_DEBUG_VIEW_CHECK

#define TAU_DEBUG_VIEW_VALUE(name, value, label, key, kind, output) value,
        constexpr u32 DEBUG_VIEW_VALUES[] = {TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_VALUE)};
#undef TAU_DEBUG_VIEW_VALUE

        // DEBUG_VIEW_INFO and the dropdown index by value
        constexpr bool debug_view_values_in_order()
        {
            for (u32 i = 0; i < std::size(DEBUG_VIEW_VALUES); i++)
            {
                if (DEBUG_VIEW_VALUES[i] != i) { return false; }
            }
            return true;
        }
        static_assert(debug_view_values_in_order(), "the debug view list's values are its positions");

        debug_view_e view_debug_view(u32 name_hash)
        {
            const debug_view_e* set = view_debug_views.find(name_hash);
            return set ? *set : DEFAULT_DEBUG_VIEW;
        }

        view_level_e view_level(u32 name_hash)
        {
            const view_level_e* set = view_levels.find(name_hash);
            return set ? *set : view_level_e::FULL;
        }

        // the main view and preview views (SMAA 1x) are anti-aliased; raw and path-traced views show exact pixels
        aa_mode_e view_aa_mode(u32 name_hash, const view_settings_t& s)
        {
            if (name_hash != MAIN_VIEW && s.level != view_level_e::PREVIEW) { return aa_mode_e::OFF; }
            const debug_view_e v = view_debug_view(name_hash);
            if (v == debug_view_e::PATH_TRACED || debug_view_raw(v)) { return aa_mode_e::OFF; }
            return s.graphics.aa.mode;
        }

        const view_settings_t& world_settings() { return g_has_main ? view_settings[0] : g_world_settings; }

        // what the frame keeps of a world it draws between frames
        struct world_state_t
        {
            lighting_inputs_t lighting;
            // world_targets_t's
            f32 light_settling = 0.0f;
            sky::state_t sky;
        };
        // the frame's world's, whichever world render() gets (the GI and probes compare its lighting across a load)
        world_state_t g_main_state;
        // other worlds', dropped once a frame does not draw them
        struct other_state_t
        {
            const world_t* world = nullptr;
            u64 frame = 0;
            world_state_t state;
        };
        std::vector<other_state_t> g_other_states;

        // a world this frame draws: the frame's first (with or without a view), then the worlds other views show
        struct frame_world_t
        {
            world_t* world = nullptr;
            render_scene_t* scene = nullptr;
            world_state_t* state = nullptr;
            // another world's first view in frame_views
            u32 first_view = 0;
            world_targets_t targets;
        };
        std::vector<frame_world_t> g_worlds;
        // each view's world in g_worlds (frame_views' index)
        std::vector<u32> view_world_index;

        // the frame's world's: the main view's; another's: its first view's
        const view_settings_t& settings_of(u32 world_index)
        { return world_index == 0 ? world_settings() : view_settings[g_worlds[world_index].first_view]; }

        // after sky::resolve, before the world graph
        void resolve_lighting(world_state_t& state, const render_scene_t* rs, const view_settings_t& s)
        {
            const lighting_debug_t& d = s.debug.lighting;
            lighting_inputs_t in;
            if (rs)
            {
                in.dir_light = rs->dir_light.valid && d.dir_light;
                if (in.dir_light)
                {
                    in.dir_light_shadows = rs->dir_light.shadows;
                    in.dir_light_direction = rs->dir_light.direction;
                    in.dir_light_color = rs->dir_light.color;
                    in.dir_light_cos = rs->dir_light.cos_radius;
                }
                in.sky_radiance = rs->environment.sky_radiance;
                in.sky_rotation = rs->environment.sky_rotation;
            }
            in.sky_version = state.sky.version;
            in.local_lights = d.local_lights;
            in.decal_lights = d.decal_lights;
            in.light_grid_culling = d.light_grid_culling;
            in.ambient_scale = s.graphics.lighting.ambient_scale;
            in.shadowed_lights = s.graphics.gi.cache_shadowed_lights;
            in.untested_rays = s.graphics.shadows.untested_rays;
            in.version = state.lighting.version;
            if (!(in == state.lighting)) { in.version++; }
            constexpr f32 SETTLE_FRAMES = 96.0f;
            state.light_settling =
                std::max(lighting_change(state.lighting, in), state.light_settling - 1.0f / SETTLE_FRAMES);
            state.lighting = in;
        }

        render_view_t build_view(const pending_view_t& p, VkExtent2D extent, const view_settings_t& s)
        {
            render_view_t v;
            v.name_hash = p.name_hash;
            v.label = p.desc.label;
            v.aa_mode = view_aa_mode(p.name_hash, s);
            v.output_extent = extent;
            v.extent = aa::render_extent(v.aa_mode, s.graphics.aa.render_scale, extent);
            // the output's: the render size's rounding keeps the image's shape
            const f32 aspect = extent.height ? static_cast<f32>(extent.width) / static_cast<f32>(extent.height) : 1.0f;
            const camera_system::camera_matrices_t m = camera_system::matrices(
                p.desc.position, p.desc.forward, p.desc.up, p.desc.fov_deg, aspect, p.desc.z_near);
            v.view = m.view;
            v.projection = m.projection;
            v.unjittered_projection = m.projection;
            v.position = p.desc.position;
            v.z_near = p.desc.z_near;
            v.camera_key = p.camera_key;
            v.jitter = aa::jitter(v.aa_mode, g_noise_frame + noise_offset(), s.graphics.aa.render_scale);
            const bool jittered = v.jitter.x != 0.0f || v.jitter.y != 0.0f;
            if (jittered && v.extent.width && v.extent.height)
            {
                // an NDC translation after the projection (any projection): clip.xy += 2 jitter / size x clip.w
                const vec2 ndc = vec2(2.0f * v.jitter.x / static_cast<f32>(v.extent.width),
                                      2.0f * v.jitter.y / static_cast<f32>(v.extent.height));
                for (i32 c = 0; c < 4; c++)
                {
                    v.projection[c][0] += ndc.x * v.projection[c][3];
                    v.projection[c][1] += ndc.y * v.projection[c][3];
                }
            }
            v.view_proj = jittered ? v.projection * v.view : m.view_proj;
            return v;
        }

        mat4 rows_to_mat4(const gpu::float4x4& m)
        {
            mat4 out;
            for (i32 r = 0; r < 4; r++)
            {
                for (i32 c = 0; c < 4; c++) { out[c][r] = m.rows[r][c]; }
            }
            return out;
        }

        void fill_view_camera(gpu::GlobalData& globals, const render_view_t& view)
        {
            globals.view = view.view;
            globals.projection = view.projection;

            const mat4 final_view_proj = g_pre_rotation * view.view_proj;
            globals.view_proj = final_view_proj;
            globals.jitter = view.jitter;
            // last frame's, kept per view
            prev_view_t& prev = g_prev_views.get(view.name_hash);
            if (const mat4* carry = g_rebases.find(view.name_hash); carry && prev.valid)
            {
                prev.view_proj = prev.view_proj * inverse(*carry);
                prev.position = transform_point(*carry, prev.position);
            }
            globals.prev_view_proj = prev.valid ? prev.view_proj : final_view_proj;
            globals.prev_jitter = prev.valid ? prev.jitter : view.jitter;
            globals.prev_camera_rel = prev.valid ? prev.position - view.position : vec3();
            prev.valid = true;
            prev.view_proj = final_view_proj;
            prev.jitter = view.jitter;
            prev.position = view.position;

            // the rotation alone: the camera at the origin
            mat4 view_rot = view.view;
            view_rot[3] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
            globals.inv_view_proj_rel = inverse(g_pre_rotation * view.projection * view_rot);

            globals.render_size = {view.extent.width, view.extent.height};
            globals.inv_render_size = vec2(view.extent.width ? 1.0f / static_cast<f32>(view.extent.width) : 0.0f,
                                           view.extent.height ? 1.0f / static_cast<f32>(view.extent.height) : 0.0f);
            globals.camera_pos = vec4(view.position, 0.0f);
            globals.pixel_spread =
                view.extent.height ? 2.0f / (std::fabs(view.projection[1][1]) * static_cast<f32>(view.extent.height))
                                   : 0.0f;
            // the surfaces' derivatives step over the texture levels' grid: finer by the anti-aliasing's bias
            const VkExtent2D lod = aa::lod_extent(view.aa_mode, view.extent, view.output_extent);
            globals.lod_size = {lod.width, lod.height};
        }

        // the main view's regions' own world grids (GlobalData.region_grids), after the view's probes
        void fill_region_grids(const graph::graph_t& g, const view_targets_t& t, gpu::GlobalData& globals)
        {
            globals.region_grids = 0;
            if (!t.main || t.regions.count == 0) { return; }
            gpu::RegionGrids table[TAU_REGIONS_MAX] = {};
            u32 count = 0;
            for (const regions::region_t& r : regions::list())
            {
                if (!r.grids || r.id > TAU_REGIONS_MAX) { continue; }
                const view_targets_t::region_grids_t& rg = t.region_grids[r.id - 1];
                gpu::RegionGrids& e = table[r.id - 1];
                e.lights = rg.lights.valid() && graph::realized(g, rg.lights) ? graph::address(g, rg.lights) : 0;
                e.decals = rg.decals.valid() && graph::realized(g, rg.decals) ? graph::address(g, rg.decals) : 0;
                e.probes = reflection_probes::region_data(g, t, r.id);
                e.center = rg.center;
                count = std::max(count, r.id);
            }
            // a row per region this frame: shaders index by any region pixel's id, one without grids reads zeros
            if (count > 0)
            {
                const u32 rows = std::min<u32>(std::max(count, t.regions.count), TAU_REGIONS_MAX);
                globals.region_grids = upload_frame_data(table, rows * sizeof(gpu::RegionGrids));
            }
        }

        // a view region's globals: the main view's (its lighting, tables, regions) with the camera fill_view_camera and
        // the region's planning wrote into cam (regions.h)
        gpu::GlobalData region_globals(const gpu::GlobalData& main, const gpu::GlobalData& cam)
        {
            gpu::GlobalData r = main;
            r.view = cam.view;
            r.view_proj = cam.view_proj;
            r.prev_view_proj = cam.prev_view_proj;
            r.camera_pos = cam.camera_pos;
            r.inv_view_proj_rel = cam.inv_view_proj_rel;
            r.prev_camera_rel = cam.prev_camera_rel;
            return r;
        }

        // a jittered or upscaled view's globals as filled, the projection without the jitter, the sizes the output's
        void fill_overlay_globals(gpu::GlobalData& dst, const gpu::GlobalData& src, const render_view_t& view)
        {
            dst = src;
            const mat4 view_proj = view.unjittered_projection * view.view;
            dst.projection = view.unjittered_projection;
            dst.view_proj = g_pre_rotation * view_proj;
            dst.jitter = vec2();
            mat4 view_rot = view.view;
            view_rot[3] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
            dst.inv_view_proj_rel = inverse(g_pre_rotation * view.unjittered_projection * view_rot);
            if (!view.upscaled()) { return; }
            const VkExtent2D out = view.output_extent;
            dst.render_size = {out.width, out.height};
            dst.inv_render_size = vec2(out.width ? 1.0f / static_cast<f32>(out.width) : 0.0f,
                                       out.height ? 1.0f / static_cast<f32>(out.height) : 0.0f);
            dst.lod_size = {out.width, out.height};
            dst.pixel_spread =
                out.height ? 2.0f / (std::fabs(view.unjittered_projection[1][1]) * static_cast<f32>(out.height)) : 0.0f;
        }

        swapchain::present_e present_mode()
        { return settings::get().renderer.vsync ? swapchain::present_e::VSYNC : swapchain::present_e::UNCAPPED; }
    } // namespace

    f32 lighting_change(const lighting_inputs_t& a, const lighting_inputs_t& b)
    {
        // a full change in a frame: this relative irradiance change, or the light turned this far (radians: shadows
        // and the bounce light they shape move much faster than the irradiance)
        constexpr f32 FULL_CHANGE = 0.05f;
        constexpr f32 FULL_TURN = radians(0.05f);
        if (a == b) { return 0.0f; }
        if (a.dir_light != b.dir_light || a.dir_light_shadows != b.dir_light_shadows ||
            a.sky_version != b.sky_version || a.local_lights != b.local_lights || a.decal_lights != b.decal_lights ||
            a.light_grid_culling != b.light_grid_culling || a.shadowed_lights != b.shadowed_lights ||
            a.untested_rays != b.untested_rays)
        {
            return 1.0f;
        }
        const auto lum = [](const vec3& c)
        { return 0.2126f * std::fabs(c.x) + 0.7152f * std::fabs(c.y) + 0.0722f * std::fabs(c.z); };
        // each light's share of the two frames' brighter lighting
        const f32 dir = a.dir_light ? std::max(lum(a.dir_light_color), lum(b.dir_light_color)) : 0.0f;
        const f32 sky = PI * std::max(lum(a.sky_radiance), lum(b.sky_radiance));
        const f32 total = dir + sky;
        f32 d = 0.0f;
        if (total > 0.0f)
        {
            if (a.dir_light)
            {
                // atan2: exact for small angles (acos of a dot near 1 is not)
                const f32 turn = std::atan2(length(cross(a.dir_light_direction, b.dir_light_direction)),
                                            dot(a.dir_light_direction, b.dir_light_direction));
                const f32 cone = std::fabs(std::acos(std::clamp(a.dir_light_cos, -1.0f, 1.0f)) -
                                           std::acos(std::clamp(b.dir_light_cos, -1.0f, 1.0f)));
                d = std::max({d, (turn + cone) / FULL_TURN * dir / total,
                              lum(a.dir_light_color - b.dir_light_color) / total / FULL_CHANGE});
            }
            const f32 spin = std::fabs(std::remainder(a.sky_rotation - b.sky_rotation, 2.0f * PI));
            d = std::max(
                {d, spin / FULL_TURN * sky / total, PI * lum(a.sky_radiance - b.sky_radiance) / total / FULL_CHANGE});
        }
        const f32 ambient = std::max(std::fabs(a.ambient_scale), std::fabs(b.ambient_scale));
        if (ambient > 0.0f) { d = std::max(d, std::fabs(a.ambient_scale - b.ambient_scale) / ambient / FULL_CHANGE); }
        return std::min(d, 1.0f);
    }

    void register_producer(const char* name, i32 order, producer_fn_t fn)
    {
        const u32 name_hash = hash_string(name);
        for (producer_t& p : g_producers)
        {
            if (p.name_hash == name_hash)
            {
                p.name = name;
                p.order = order;
                p.fn = fn;
                return;
            }
        }
        g_producers.push_back({name_hash, name, order, fn});
        std::sort(g_producers.begin(), g_producers.end(), [](const producer_t& a, const producer_t& b)
                  { return a.order != b.order ? a.order < b.order : a.name_hash < b.name_hash; });
    }

    void register_frame_producer(const char* name, i32 order, frame_producer_fn_t fn)
    {
        const u32 name_hash = hash_string(name);
        for (frame_producer_t& p : g_frame_producers)
        {
            if (p.name_hash == name_hash)
            {
                p.name = name;
                p.order = order;
                p.fn = fn;
                return;
            }
        }
        g_frame_producers.push_back({name_hash, name, order, fn});
        std::sort(g_frame_producers.begin(), g_frame_producers.end(),
                  [](const frame_producer_t& a, const frame_producer_t& b)
                  { return a.order != b.order ? a.order < b.order : a.name_hash < b.name_hash; });
    }

    namespace
    {
        // producers whose code is in that module
        template <typename T>
        u32 remove_of(std::vector<T>& producers, void* module_base)
        {
            const auto first =
                std::remove_if(producers.begin(), producers.end(), [module_base](const T& p)
                               { return os::module_base_of(reinterpret_cast<const void*>(p.fn)) == module_base; });
            const u32 removed = static_cast<u32>(producers.end() - first);
            producers.erase(first, producers.end());
            return removed;
        }

        u32 remove_producers_of(void* module_base)
        { return remove_of(g_producers, module_base) + remove_of(g_frame_producers, module_base); }

        const modules::unload_hook_registrar_t g_unload({"render feature(s)", &remove_producers_of});
    } // namespace

    void init()
    {
        if (!ctx.caps.headless)
        {
            g_swapchain.surface = ctx.surface;
            g_swapchain.present = present_mode();
            build_swapchain();
            g_logical_extent = g_swapchain.logical_extent;
        }

        void* tracy = nullptr;
#ifdef TAU_ENABLE_PROFILING
        VkCommandPoolCreateInfo tracy_pool_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = ctx.queue_fam_indices.graphics_family.value(),
        };

        VkCommandPool tracy_pool;
        vkCreateCommandPool(ctx.device, &tracy_pool_info, nullptr, &tracy_pool);

        VkCommandBufferAllocateInfo tracy_alloc_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = tracy_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };

        VkCommandBuffer tracy_cmd;
        vkAllocateCommandBuffers(ctx.device, &tracy_alloc_info, &tracy_cmd);

        tracy_vk_ctx = TracyVkContext(ctx.physical_device, ctx.device, ctx.graphics_queue, tracy_cmd);
        tracy = tracy_vk_ctx;

        vkDestroyCommandPool(ctx.device, tracy_pool, nullptr);
#endif
        g_cache = graph::create_cache();
        graph::set_profiler(g_cache, tracy);
        g_settings_version = 0;
        g_trim_countdown = 0;

        auto create_mapped_buffer = [](const char* name, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                                       VmaAllocation& alloc, void*& mapped_mem)
        {
            VkBufferCreateInfo buf_info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            VmaAllocationCreateInfo alloc_info = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };

            VmaAllocationInfo vma_alloc_info;
            VK_CHECK(device::create_buffer(buf_info, alloc_info, {device::memory_category::SCENE_TABLES, name}, buffer,
                                           alloc, &vma_alloc_info));
            device::name(buffer, VK_OBJECT_TYPE_BUFFER, name);
            mapped_mem = vma_alloc_info.pMappedData;
        };

        VkDeviceSize min_alignment = ctx.properties.limits.minUniformBufferOffsetAlignment;
        g_globals_stride = static_cast<u32>((sizeof(gpu::GlobalData) + min_alignment - 1) & ~(min_alignment - 1));

        void* mapped_global_data;
        create_mapped_buffer("GlobalData", g_globals_stride * MAX_FRAMES_IN_FLIGHT * GLOBALS_SLOTS,
                             VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, g_globals_buffer,
                             g_globals_alloc, mapped_global_data);

        g_globals_mapped = static_cast<u8*>(mapped_global_data);

        VkDescriptorBufferInfo ubo_info = {
            .buffer = g_globals_buffer,
            .offset = 0,
            .range = sizeof(gpu::GlobalData),
        };

        VkWriteDescriptorSet write_desc = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = bindless::frame_set(),
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &ubo_info,
        };
        vkUpdateDescriptorSets(ctx.device, 1, &write_desc, 0, nullptr);

        // before any mesh or material loads: they register their parts and rows
        geometry::init();
        materials::init();
        post::init();
        ray_view::init();
        path_trace::init();
        hiz::init();
        visbuffer::init();
        rebase::init();
        lighting::init();
        world_grid::init();
        light_grid::init();
        dir_light_shadows::init();
        dir_light_shadow_filter::init();
        light_shadows::init();
        gi::init();
        gi_screen::init();
        reflections::init();
        reflection_probes::init();
        volumetrics::init();
        transparency::init();
        particles::init();
        gi_occlusion::init();
        exposure::init();
        sky::init();
        noise::init();
        skinning::init();
        sway::init();

        g_fallbacks.default_tex = assets::pin(assets::load<texture_t>("engine://assets/textures/default_white.png"));
        g_fallbacks.texture = assets::pin(assets::load<texture_t>(FALLBACK_TEXTURE_PATH));
        g_fallbacks.mesh = assets::pin(assets::load<mesh_t>(FALLBACK_MESH_PATH));
        g_fallbacks.material = assets::pin(assets::load<material_t>(FALLBACK_MATERIAL_PATH));
        g_fallbacks.default_material = assets::pin(assets::load<material_t>(DEFAULT_MATERIAL_PATH));
        g_fallbacks.pending_material = assets::pin(assets::load<material_t>(PENDING_MATERIAL_PATH));

        overlay::init();
        ui_pass::init();
        outline::init();
        decals::init();
        stats::init();
    }

    void reset_assets()
    {
        post::shutdown();
        ray_view::shutdown();
        path_trace::shutdown();
        hiz::shutdown();
        visbuffer::shutdown();
        rebase::shutdown();
        lighting::shutdown();
        light_grid::shutdown();
        world_grid::shutdown();
        dir_light_shadows::shutdown();
        dir_light_shadow_filter::shutdown();
        light_shadows::shutdown();
        gi::shutdown();
        gi_occlusion::shutdown();
        gi_screen::shutdown();
        reflections::shutdown();
        reflection_probes::shutdown();
        volumetrics::shutdown();
        transparency::shutdown();
        particles::shutdown();
        exposure::shutdown();
        sky::shutdown();
        // its readers see a new sky
        g_main_state.sky = {.version = g_main_state.sky.version + 1};
        g_other_states.clear();
        profile_blend::shutdown();
        noise::shutdown();
        outline::shutdown();
        decals::shutdown();
        skinning::shutdown();
        sway::shutdown();
        assets::unpin(g_fallbacks.default_tex);
        assets::unpin(g_fallbacks.texture);
        assets::unpin(g_fallbacks.mesh);
        assets::unpin(g_fallbacks.material);
        assets::unpin(g_fallbacks.default_material);
        assets::unpin(g_fallbacks.pending_material);
    }

    void shutdown()
    {
        stats::shutdown();
        geometry::shutdown();
        materials::shutdown();
        overlay::shutdown();
        ui_pass::shutdown();
        graph::destroy_cache(g_cache);
        g_cache = nullptr;

        if (g_globals_buffer != VK_NULL_HANDLE) { device::destroy_buffer(g_globals_buffer, g_globals_alloc); }
        g_globals_buffer = VK_NULL_HANDLE;
        swapchain::destroy(g_swapchain);

#ifdef TAU_ENABLE_PROFILING
        if (tracy_vk_ctx) { TracyVkDestroy(tracy_vk_ctx); }
        tracy_vk_ctx = nullptr;
#endif
    }

    void begin()
    {
        if (image_acquired || g_late_acquire > 0 || tau::window::minimized() ||
            (g_swapchain.handle == VK_NULL_HANDLE && !ctx.caps.headless))
        {
            return;
        }
        image_acquired = acquire(&acquired_index);
    }

    void on_window_resized()
    {
        g_swapchain.rebuild = true;
        g_late_acquire = LATE_ACQUIRE_FRAMES;
    }

    namespace
    {
        // the colour and depth with last frame's beside them; the depth comes from the visibility buffer; last frame's
        // colour only where it held the lit image (screen reuse reads it as radiance)
        void declare_scene(graph::graph_t& g, view_targets_t& v)
        {
            const VkExtent2D extent = v.view.extent;
            const graph::image_desc_t color_desc = {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                                    .width = extent.width,
                                                    .height = extent.height,
                                                    .clear = {.color = {{0.18f, 0.18f, 0.18f, 1.0f}}},
                                                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
            // reverse depth: far is 0; transfer both ways for G-buffer dumps and loads
            const graph::image_desc_t depth_desc = {
                .format = ctx.depth_format,
                .width = extent.width,
                .height = extent.height,
                .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
            if (v.settings->level != view_level_e::FULL)
            {
                v.scene_color = graph::create_image(g, "SceneColor", color_desc);
                v.scene_depth = graph::create_image(g, "SceneDepth", depth_desc);
                return;
            }
            const history::pair_t color = history::persistent_pair(g, v.history, "SceneColor", color_desc);
            v.scene_color = color.current;
            const prev_view_t* prev = g_prev_views.find(v.view.name_hash);
            v.prev.color = color.valid && prev && prev->scene_lit ? color.previous : graph::image_h{};
            const history::pair_t depth = history::persistent_pair(g, v.history, "SceneDepth", depth_desc);
            v.scene_depth = depth.current;
            v.prev.depth = depth.previous;
        }

        // drawn, overlays over it; an output target is sampled by the editor's viewport, copied by readbacks
        graph::image_h declare_output(graph::graph_t& g, const output_target_t& out, graph::image_h swapchain)
        {
            if (out.target_hash == "Swapchain"_h && swapchain.valid()) { return swapchain; }
            return graph::persistent_image(g, "OutputTarget",
                                           {.format = ctx.surface_format.format,
                                            .width = out.extent.width,
                                            .height = out.extent.height,
                                            .clear = out.canvas ? VkClearValue{} : OUTPUT_CLEAR,
                                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                            .attach_alias = ctx.surface_gamma_format != VK_FORMAT_UNDEFINED},
                                           out.target_hash);
        }

        // a neutral grey under debug views, or where nothing is shaded
        void clear_color(graph::graph_t& g, const view_targets_t& v)
        {
            const graph::pass_h pass = graph::add_pass(g, "SceneClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, v.scene_color, graph::access_e::COLOR_WRITE, graph::load_e::CLEAR);
        }

        // exposure, sky and directional light; zero without a scene
        void fill_view_lighting(gpu::GlobalData& globals, const render_scene_t* rs, const lighting_inputs_t& l,
                                const exposure::values_t& ex, const view_settings_t& s)
        {
            globals.exposure = ex.exposure;
            globals.prev_exposure = ex.prev_exposure;
            globals.ambient_scale = s.graphics.lighting.ambient_scale;
            globals.flags = s.debug.gi.surface ? 0u : TAU_GLOBAL_NO_SURFACE_GI;
            globals.ltc_lut = lighting::ltc_lut();
            globals.noise_frame = g_noise_frame;
            globals.noise_offset = noise_offset();
            globals.blue_noise = noise::blue_noise();
            if (!rs) { return; }
            globals.sky_radiance = vec4(l.sky_radiance, 0.0f);
            if (!l.dir_light) { return; }
            globals.dir_light_flags = TAU_DIR_LIGHT_VALID | (l.dir_light_shadows ? TAU_DIR_LIGHT_SHADOWS : 0u);
            globals.dir_light_direction = vec4(l.dir_light_direction, 0.0f);
            globals.dir_light_illuminance = vec4(l.dir_light_color, 0.0f);
            globals.dir_light_cos = l.dir_light_cos;
            globals.dir_light_tan =
                std::sqrt(std::max(1.0f - l.dir_light_cos * l.dir_light_cos, 0.0f)) / std::max(l.dir_light_cos, 1e-4f);
        }

        // nothing drew the depth: far everywhere
        void clear_depth(graph::graph_t& g, const view_targets_t& v)
        {
            const graph::pass_h pass = graph::add_pass(g, "DepthClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, v.scene_depth, graph::access_e::DEPTH_WRITE, graph::load_e::CLEAR);
        }

        // an output whose view is not rendered this frame
        void clear_output(graph::graph_t& g, graph::image_h output)
        {
            const graph::pass_h pass =
                graph::add_pass(g, "OutputClear", [](const graph::record_ctx_t&, const void*) {});
            graph::use(g, pass, output, graph::access_e::COLOR_WRITE, graph::load_e::CLEAR);
        }

        // a frame that did not compile records only this: the swapchain image cleared and presentable (the submit
        // still signals the frame's timeline)
        void record_fallback(VkCommandBuffer cmd, const inputs_t& in)
        {
            if (in.swapchain == VK_NULL_HANDLE) { return; }
            VkImageMemoryBarrier2 barrier = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = in.swapchain,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkDependencyInfo dependency = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = 1,
                .pImageMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(cmd, &dependency);
            const VkRenderingAttachmentInfo color = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = in.swapchain_view,
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = OUTPUT_CLEAR,
            };
            const VkRenderingInfo rendering = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = {{0, 0}, g_swapchain.extent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &color,
            };
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdEndRendering(cmd);
            barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            barrier.dstAccessMask = 0;
            barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }

        void report_failure(const char* which)
        {
            if (!g_failed_reported) { TAU_LOG_ERROR("RENDERER", "The {} graph did not compile, see above", which); }
            g_failed_reported = true;
        }

        // the scopes outside the views: the world-wide work of both graphs, the frame's own passes
        constexpr const char* WORLD_SCOPE = "World";
        constexpr const char* FRAME_SCOPE = "Frame";

        // the globals that lead to a world's tables: its first view's
        u32 world_slot(u32 world)
        {
            const auto view = std::ranges::find(view_world_index, world);
            return view != view_world_index.end() ? static_cast<u32>(view - view_world_index.begin()) : WORLD_SLOT;
        }

        void fill_world_tables(gpu::GlobalData& globals, const render_scene_t* rs)
        {
            globals.trace_root = rs ? scene::trace_root(*rs) : 0;
            globals.instances = rs ? table::address(rs->instances, 0) : 0;
            globals.mesh_parts = geometry::parts_address();
            globals.material_rows = materials::rows_address();
            globals.material_heap = material_heap::address();
            globals.sways = rs ? sway::address(*rs) : 0;
        }

        // false: it did not compile, the frame records only the fallback
        bool record_world(VkCommandBuffer cmd, const render_view_t* main)
        {
            graph::graph_t& w = g_world_graph;
            graph::begin(w, g_cache, ctx.cur_frame);
            const graph::scope_t world_scope(w, WORLD_SCOPE, graph::scope_e::GROUP);
            // deformed copies (their BLASes refit after), parts (and BLAS work), materials, then each world's
            // instances (TLAS rows name BLASes and material rows)
            {
                const graph::scope_t scope(w, "Skinning");
                skinning::build(w);
            }
            {
                const graph::scope_t scope(w, "Geometry");
                geometry::build(w);
            }
            {
                const graph::scope_t scope(w, "Materials");
                const material_t* pending = assets::get(g_fallbacks.pending_material);
                materials::set_placeholder(pending ? pending->row : table::NO_SLOT);
                materials::build(w);
            }
            for (u32 i = 0; i < g_worlds.size(); i++)
            {
                render_scene_t* rs = g_worlds[i].scene;
                if (!rs) { continue; }
                scene::derive(*rs, settings_of(i));
                // another world has no shadow maps
                sway::stir(*rs, *g_worlds[i].world, i == 0 && main ? &main->position : nullptr,
                           world_settings().graphics.shadows.sway_distance);
                // publishes its lights' tiles into their rows
                if (i == 0)
                {
                    const graph::scope_t scope(w, "Shadows");
                    light_shadows::update(w, *rs, world_settings(), g_main_state.lighting, main, frame_dt());
                }
                {
                    const graph::scope_t scope(w, "Scene");
                    scene::build(*rs, w);
                }
                {
                    const graph::scope_t scope(w, "Sway");
                    sway::build(*rs, *g_worlds[i].world, w);
                }
                const graph::scope_t scope(w, "Scene");
                scene::build_trace(*rs, w);
            }
            particles::begin_frame();
            for (u32 i = 0; i < g_worlds.size(); i++)
            {
                const graph::scope_t scope(w, "Particles");
                const frame_world_t& fw = g_worlds[i];
                particles::build(w, *fw.world,
                                 {
                                     .camera = i == 0 ? main : &frame_views[fw.first_view],
                                     .globals_offset = view_globals_offset_at(world_slot(i)),
                                     .tables = {fw.scene ? scene::instances(*fw.scene) : graph::buffer_h{},
                                                geometry::parts(w), materials::rows(w)},
                });
            }

            cpu_timers::set(cpu_timers::stage_e::GRAPH_COMPILE);
            const bool compiled = graph::compile(w);
            cpu_timers::set(cpu_timers::stage_e::GRAPH_RECORD);
            graph::execute(w, cmd);
            skinning::commit(w);
            geometry::commit(w);
            materials::commit(w);
            for (const frame_world_t& fw : g_worlds)
            {
                if (fw.scene)
                {
                    scene::commit(*fw.scene, w);
                    sway::commit(*fw.scene, w);
                }
                particles::commit(w, *fw.world);
            }
            return compiled;
        }

        // once a frame, after the view graph ran or in its place: what it did not run is redone (their state as before
        // the frame, or started over)
        void commit_view(const graph::graph_t& g)
        {
            light_shadows::commit(g);
            dir_light_shadows::commit(g);
            for (frame_world_t& fw : g_worlds) { sky::commit(g, fw.state->sky); }
            geometry_cull::commit(g);
            volumetrics::commit(g);
            gi::commit(g);
            reflection_probes::commit(g);
            path_trace::commit(g);
            exposure::commit(g);
            history::commit(g);
        }

        // a view as the graph records it
        struct view_frame_t
        {
            // its group scope's name
            std::array<char, 48> label = {};
            view_targets_t t;
            const view_profile_t* profile = nullptr;
            exposure::values_t exposure;
            bool post_enabled = true;
            // set by its passes as they are added
            bool drawn = false;
            bool lit = false;
            bool sky_only = false;
        };
        std::vector<view_frame_t> g_view_frames;
        // the main view's regions' globals slots this frame (regions::list's order)
        std::vector<u32> g_region_slots;
        // frame_outputs' images this frame (same index), the offscreen ones
        std::vector<graph::image_h> g_output_images;
        std::vector<graph::image_h> g_offscreen_outputs;

        void run_producers(graph::graph_t& g, const world_targets_t& w, const view_targets_t& v, ecs::registry_t& reg,
                           size_t& next, i32 below)
        {
            for (; next < g_producers.size() && g_producers[next].order < below; next++)
            {
                const graph::scope_t scope(g, g_producers[next].name);
                g_producers[next].fn(g, w, v, reg);
            }
        }

        // the view's visibility buffer and, when it drew, its cascades
        void record_geometry(graph::graph_t& g, const world_targets_t& w, view_frame_t& f, const render_scene_t* rs)
        {
            view_targets_t& v = f.t;
            {
                const graph::scope_t scope(g, "Geometry");
                if (debug_view_info(v.debug_view).kind == debug_view_kind_e::UNLIT) { clear_color(g, v); }
                f.drawn = visbuffer::build(g, w, v, rs);
                if (!f.drawn) { clear_depth(g, v); }
            }
            const graph::scope_t scope(g, "Shadows");
            if (f.drawn) { dir_light_shadows::build(g, w, v, rs); }
        }

        // the view's lighting (or its debug view), the post chain into its output, its producers
        void record_shading(graph::graph_t& g, const world_targets_t& w, view_frame_t& f, world_t& world)
        {
            view_targets_t& v = f.t;
            ecs::registry_t& reg = world.registry;
            const render_scene_t* rs = scene::of(world);
            const debug_view_e debug_view = v.debug_view;
            const debug_view_kind_e kind = debug_view_info(debug_view).kind;
            const bool luminance_view = debug_view == debug_view_e::LUMINANCE;
            // the path tracer in place of the lighting, the raster passes still drawn (depth, picking, outline)
            const bool traced = debug_view == debug_view_e::PATH_TRACED;
            // LIT views keep the lighting: it is the next frame's screen reuse
            const bool shaded = kind != debug_view_kind_e::UNLIT;
            const bool drawn = f.drawn;

            size_t next = 0;
            run_producers(g, w, v, reg, next, FEATURE_ORDER_LIGHTING);
            // the G-buffer as the producers above left it
            if (drawn)
            {
                const graph::scope_t scope(g, "Shadows");
                dir_light_shadow_filter::build(g, w, v);
            }
            if (drawn && shaded && !traced)
            {
                {
                    const graph::scope_t scope(g, "GI screen");
                    gi_screen::build(g, w, v);
                }
                const graph::scope_t scope(g, "Reflections");
                reflections::build(g, w, v);
            }
            if (traced)
            {
                const graph::scope_t scope(g, "Path tracer");
                f.lit = path_trace::build(g, w, v, rs);
            }
            else
            {
                const graph::scope_t scope(g, "Lighting");
                f.lit = shaded && drawn && lighting::build(g, w, v);
            }
            // nothing in front of the sky
            f.sky_only = shaded && !traced && !drawn && rs != nullptr;
            if (f.sky_only)
            {
                const graph::scope_t scope(g, "Sky");
                sky::background(g, w, v);
            }
            else if (shaded && !f.lit)
            {
                const graph::scope_t scope(g, "Lighting");
                clear_color(g, v);
            }
            const bool lit = f.lit || f.sky_only;
            // the lit image stays the next frame's screen reuse source: fog and transparency draw into other targets
            bool fogged = false;
            if (lit && !traced)
            {
                const graph::scope_t scope(g, "Fog");
                fogged = volumetrics::apply(g, w, v);
            }
            if (lit && !traced && (debug_view == debug_view_e::OFF || luminance_view))
            {
                const graph::scope_t scope(g, "Transparency");
                transparency::build(g, w, v, scene::of(world), fogged);
            }
            // where the producers (captures) see it, like the lit HDR
            {
                const graph::scope_t scope(g, "Debug views");
                light_shadows::view(g, w, v, rs);
                gi::view(g, w, v);
                gi_screen::view(g, w, v);
                reflections::view(g, v);
                reflection_probes::view(g, w, v);
            }

            run_producers(g, w, v, reg, next, FEATURE_ORDER_AFTER_POST);
            {
                const graph::scope_t scope(g, "Debug views");
                ray_view::build(g, w, v, rs);
            }
            const bool raw = debug_view_raw(debug_view);
            {
                const graph::scope_t scope(g, "Exposure");
                // the lit HDR as post reads it; LIT views keep the lit image's exposure
                exposure::build(g, v, lit && kind == debug_view_kind_e::SHADED, luminance_view);
            }
            {
                const graph::scope_t scope(g, "Post");
                // the projection's focal lengths (y flipped)
                const vec2 tan_half_fov = vec2(1.0f / std::abs(v.view.unjittered_projection[0][0]),
                                               1.0f / std::abs(v.view.unjittered_projection[1][1]));
                post::build(g, v,
                            {
                                .scene = rs,
                                .profile = f.profile,
                                .effects = f.post_enabled && !raw,
                                .raw = raw,
                                .bloom = v.settings->graphics.post.bloom,
                                .aa = {// the path tracer's image as it converged
                                       .mode = v.view.aa_mode,
                                       .jitter = v.view.jitter,
                                       .output = v.view.output_extent,
                                       .sharpness = v.settings->graphics.aa.sharpness,
                                       .z_near = v.view.z_near,
                                       .tan_half_fov = tan_half_fov,
                                       .history = v.history,
                                       .motion = v.gbuffer.motion,
                                       .depth = v.scene_depth,
                                       .prev_depth = v.prev.depth,
                                       .opaque = v.opaque_color,
                                       .coverage = v.covered ? v.scene_color : graph::image_h{}}
                });
            }
            run_producers(g, w, v, reg, next, std::numeric_limits<i32>::max());
        }

        void record_graph(VkCommandBuffer cmd, const inputs_t& in)
        {
            cpu_timers::set(cpu_timers::stage_e::GRAPH_BUILD);
            graph::begin_frame(g_cache);
            volumetrics::begin_frame();
            trim_after_settings_change();
            world_t& world = *g_worlds[0].world;
            ecs::registry_t& reg = world.registry;
            const render_scene_t* rs = g_worlds[0].scene;
            const render_view_t* main = g_has_main ? &frame_views[0] : nullptr;
            for (u32 i = 0; i < g_worlds.size(); i++)
            {
                frame_world_t& fw = g_worlds[i];
                sky::resolve(fw.state->sky, fw.scene);
                resolve_lighting(*fw.state, fw.scene, settings_of(i));
            }

            if (!record_world(cmd, main))
            {
                report_failure("world");
                record_fallback(cmd, in);
                // no view graph: the light shadow faces the world build picked are picked again
                graph::begin(g_graph, g_cache, ctx.cur_frame);
                commit_view(g_graph);
                return;
            }

            cpu_timers::set(cpu_timers::stage_e::GRAPH_BUILD);
            graph::graph_t& g = g_graph;
            graph::begin(g, g_cache, ctx.cur_frame);
            // the world graph's tables as this graph's resources
            geometry::import(g);
            materials::import(g);
            for (u32 i = 0; i < g_worlds.size(); i++)
            {
                frame_world_t& fw = g_worlds[i];
                if (fw.scene) { scene::import(*fw.scene, g); }
                world_targets_t& t = fw.targets;
                t = {};
                t.main = i == 0;
                t.main_view = i > 0 ? frame_views[fw.first_view].name_hash : main ? main->name_hash : MAIN_VIEW;
                t.settings = &settings_of(i);
                t.lighting = &fw.state->lighting;
                t.light_settling = fw.state->light_settling;
                t.tables = {fw.scene ? scene::instances(*fw.scene) : graph::buffer_h{}, geometry::parts(g),
                            materials::rows(g)};
            }
            world_targets_t& w = g_worlds[0].targets;

            // each view's history, post profile and exposure, before any pass reads them
            const u32 view_count = static_cast<u32>(frame_views.size());
            g_view_frames.resize(view_count);
            for (u32 i = 0; i < view_count; i++)
            {
                const render_view_t& view = frame_views[i];
                const frame_world_t& fw = g_worlds[view_world_index[i]];
                const render_scene_t* vrs = fw.scene;
                view_frame_t& f = g_view_frames[i];
                f = {};
                if (view.label) { std::snprintf(f.label.data(), f.label.size(), "%s", view.label); }
                else if (view.name_hash == MAIN_VIEW) { std::snprintf(f.label.data(), f.label.size(), "Main view"); }
                else
                {
                    std::snprintf(f.label.data(), f.label.size(), "View %#010x", view.name_hash);
                }
                const graph::scope_t view_scope(g, f.label.data(), graph::scope_e::GROUP);
                f.t.view = view;
                f.t.world = fw.world;
                f.t.settings = &view_settings[i];
                f.t.debug_view = view_debug_view(view.name_hash);
                f.t.main = i == 0 && g_has_main;
                f.t.history = history::begin({.view_hash = view.name_hash,
                                              .extent = view.extent,
                                              .position = view.position,
                                              .forward = -vec3(view.view[0][2], view.view[1][2], view.view[2][2]),
                                              .camera_key = view.camera_key,
                                              .scene = vrs ? vrs->generation : 0,
                                              .carry = g_rebases.find(view.name_hash)},
                                             g_frame_number);
                const bool* post_flag = view_post_processing.find(view.name_hash);
                f.post_enabled = post_flag == nullptr || *post_flag;
                f.profile = &profile_blend::resolve(view.name_hash, post::base_profile(vrs, f.post_enabled), vrs,
                                                    view.position);
                // its globals, its overlays' copy and the main view's regions' (the main view's with their cameras):
                // the view graph's first passes write them
                u32 offsets[2 + TAU_REGIONS_MAX];
                u32 offset_count = 0;
                offsets[offset_count++] = view_globals_offset_at(i);
                const u32* overlay = g_overlay_offsets[ctx.cur_frame].find(view.name_hash);
                if (overlay) { offsets[offset_count++] = *overlay; }
                if (f.t.main)
                {
                    for (const u32 slot : g_region_slots) { offsets[offset_count++] = view_globals_offset_at(slot); }
                }
                const bool exposure_restart = f.t.history.restart || (vrs && vrs->exposure_restart);
                const graph::scope_t scope(g, "Exposure");
                f.exposure = exposure::begin(g, view.name_hash, f.t.main, *f.profile, exposure_restart,
                                             g_globals_buffer, {offsets, offset_count});
            }
            {
                const graph::scope_t world_scope(g, WORLD_SCOPE, graph::scope_e::GROUP);
                const graph::scope_t scope(g, "Sky");
                if (main) { sky::build(g, w, g_main_state.sky, rs); }
                for (u32 i = 1; i < g_worlds.size(); i++)
                {
                    frame_world_t& fw = g_worlds[i];
                    sky::build(g, fw.targets, fw.state->sky, fw.scene);
                }
            }

            // the addresses as built (a table may have grown), before the GPU reads any view's globals
            for (u32 i = 0; i < std::max(view_count, 1u); i++)
            {
                const frame_world_t& fw = g_worlds[i < view_count ? view_world_index[i] : 0];
                const render_scene_t* vrs = fw.scene;
                gpu::GlobalData* globals = view_globals(i);
                fill_world_tables(*globals, vrs);
                fill_view_lighting(*globals, vrs, fw.state->lighting,
                                   i < view_count ? g_view_frames[i].exposure : exposure::values_t{},
                                   i < view_count ? view_settings[i] : world_settings());
            }
            if (world_slot(0) == WORLD_SLOT) { fill_world_tables(*view_globals(WORLD_SLOT), rs); }

            for (view_frame_t& f : g_view_frames)
            {
                const graph::scope_t view_scope(g, f.label.data(), graph::scope_e::GROUP);
                const graph::scope_t scope(g, "View targets");
                declare_scene(g, f.t);
            }
            graph::image_h swapchain_image;
            if (in.swapchain != VK_NULL_HANDLE)
            {
                swapchain_image = graph::import_image(g, "Swapchain", in.swapchain, in.swapchain_view,
                                                      {.format = ctx.surface_format.format,
                                                       .width = g_swapchain.extent.width,
                                                       .height = g_swapchain.extent.height,
                                                       .clear = OUTPUT_CLEAR},
                                                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                                      BINDLESS_NONE, in.swapchain_gamma_view);
            }
            for (u32 i = 0; i < view_count; i++)
            {
                view_frame_t& f = g_view_frames[i];
                const graph::scope_t view_scope(g, f.label.data(), graph::scope_e::GROUP);
                const graph::scope_t scope(g, "Output");
                f.t.final_output = declare_output(g, view_outputs[i], swapchain_image);
                f.t.final_is_swapchain = f.t.final_output == swapchain_image;
            }

            if (main)
            {
                view_frame_t& m = g_view_frames[0];
                // around the main view
                {
                    const graph::scope_t world_scope(g, WORLD_SCOPE, graph::scope_e::GROUP);
                    const graph::scope_t scope(g, "Light grid");
                    light_grid::build(g, w, rs, main->position);
                    light_grid::build_regions(g, w, m.t);
                }
                {
                    const graph::scope_t view_scope(g, m.label.data(), graph::scope_e::GROUP);
                    record_geometry(g, w, m, rs);
                }
                {
                    const graph::scope_t world_scope(g, WORLD_SCOPE, graph::scope_e::GROUP);
                    // the camera-centred world data, from the main view's cascades, decals and fog grid
                    {
                        const graph::scope_t scope(g, "Shadows");
                        light_shadows::build(g, w, rs);
                    }
                    // the medium, and the froxels' source the GI's world passes read (last frame's)
                    {
                        const graph::scope_t scope(g, "Fog");
                        volumetrics::begin(g, w, m.t, rs);
                    }
                    {
                        const graph::scope_t scope(g, "GI");
                        gi::build(g, w, m.t, rs, m.exposure.latest);
                    }
                    // their hits read the GI's world data
                    {
                        const graph::scope_t scope(g, "Reflection probes");
                        reflection_probes::build(g, w, m.t, rs, m.exposure.latest);
                    }
                    // the froxels read the GI's world data; the screen GI's rays read them
                    {
                        const graph::scope_t scope(g, "Fog");
                        volumetrics::build(g, w, m.t);
                    }
                }
                // no world data: no screen GI kept either
                if (!w.gi.cache.valid()) { gi_screen::release(g); }
                const graph::scope_t view_scope(g, m.label.data(), graph::scope_e::GROUP);
                record_shading(g, w, m, world);
            }
            // the frame's world's other views, then other worlds' (each world's light grid around its first view)
            for (u32 i = main ? 1u : 0u; i < view_count; i++)
            {
                frame_world_t& fw = g_worlds[view_world_index[i]];
                if (view_world_index[i] != 0 && i == fw.first_view)
                {
                    const graph::scope_t world_scope(g, WORLD_SCOPE, graph::scope_e::GROUP);
                    const graph::scope_t scope(g, "Light grid");
                    light_grid::build(g, fw.targets, fw.scene, frame_views[i].position);
                }
                const graph::scope_t view_scope(g, g_view_frames[i].label.data(), graph::scope_e::GROUP);
                record_geometry(g, fw.targets, g_view_frames[i], fw.scene);
                record_shading(g, fw.targets, g_view_frames[i], *fw.world);
            }

            // every output is drawn: the ones whose view is not rendered are cleared
            std::optional<graph::scope_t> frame_scope(std::in_place, g, FRAME_SCOPE, graph::scope_e::GROUP);
            std::optional<graph::scope_t> output_scope(std::in_place, g, "Output");
            g_output_images.clear();
            g_offscreen_outputs.clear();
            bool swapchain_drawn = false;
            for (const output_target_t& out : frame_outputs)
            {
                const auto shown = std::ranges::find(view_outputs, out.target_hash, &output_target_t::target_hash);
                const graph::image_h image = shown != view_outputs.end()
                                                 ? g_view_frames[shown - view_outputs.begin()].t.final_output
                                                 : declare_output(g, out, swapchain_image);
                if (shown == view_outputs.end()) { clear_output(g, image); }
                if (out.canvas) { ui_pass::build_canvas(g, out.target_hash, out.extent, image); }
                g_output_images.push_back(image);
                if (image == swapchain_image) { swapchain_drawn = true; }
                else
                {
                    g_offscreen_outputs.push_back(image);
                }
            }
            output_scope.reset();
            frame_scope.reset();
            const frame_targets_t ft = {
                .swapchain = swapchain_image, .swapchain_drawn = swapchain_drawn, .outputs = g_offscreen_outputs};
            for (const frame_producer_t& p : g_frame_producers)
            {
                const graph::scope_t scope(g, p.name);
                p.fn(g, ft, reg);
            }
            // the history pairs this frame left out (a feature off, another AA mode) are freed
            history::end_frame(g, g_frame_number);

            cpu_timers::set(cpu_timers::stage_e::GRAPH_COMPILE);
            const bool compiled = graph::compile(g);
            cpu_timers::set(cpu_timers::stage_e::GRAPH_RECORD);
            if (!compiled)
            {
                report_failure("view");
                record_fallback(cmd, in);
                commit_view(g);
                return;
            }
            g_failed_reported = false;

            for (u32 i = 0; i < view_count; i++)
            {
                const view_frame_t& f = g_view_frames[i];
                const world_targets_t& vw = g_worlds[view_world_index[i]].targets;
                g_prev_views.get(f.t.view.name_hash).scene_lit = f.lit || f.sky_only;
                // the cascades' addresses and slots exist once compiled
                gpu::GlobalData& globals = *view_globals(i);
                dir_light_shadows::fill_globals(g, f.t, globals);
                light_shadows::fill_globals(g, vw, globals);
                sky::fill_globals(g, vw, globals);
                const graphics_settings_t& set = f.t.settings->graphics;
                if (set.gi.enabled) { gi::fill_globals(g, vw, g_view_frames[0].t, globals); }
                reflections::fill_globals(f.t, globals);
                if (set.probes.enabled) { reflection_probes::fill_globals(g, vw, globals); }
                fill_region_grids(g, f.t, globals);
                volumetrics::fill_globals(g, f.t, globals);
                // the overlays' copy of a jittered view, once it is complete
                const u32* overlay = g_overlay_offsets[ctx.cur_frame].find(f.t.view.name_hash);
                if (overlay != nullptr)
                {
                    fill_overlay_globals(*reinterpret_cast<gpu::GlobalData*>(g_globals_mapped + *overlay), globals,
                                         frame_views[i]);
                }
            }
            // the regions': the main view's (its lighting, tables, regions) with their own cameras
            if (view_count > 0 && g_has_main)
            {
                gpu::GlobalData& main_globals = *view_globals(0);
                regions::fill_globals(g, g_view_frames[0].t, main_globals);
                for (size_t k = 0; k < g_region_slots.size(); k++)
                {
                    gpu::GlobalData& r = *view_globals(g_region_slots[k]);
                    r = region_globals(main_globals, r);
                    // the fog as the main camera sees it through the links
                    if (const VkDeviceAddress fog = volumetrics::region_fog()) { r.fog = fog; }
                    dir_light_shadows::fill_region_globals(g, g_view_frames[0].t, regions::list()[k].id, r);
                    // its glass and its probe grid's build read its own probes
                    r.region_grids = 0;
                    if (const u64 probes = reflection_probes::region_data(g, g_view_frames[0].t, regions::list()[k].id))
                    {
                        r.refl_probes = probes;
                    }
                }
            }

            g_output_texture_ids.clear();
            for (size_t i = 0; i < frame_outputs.size(); i++)
            {
                if (g_output_images[i] == swapchain_image) { continue; }
                g_output_texture_ids[frame_outputs[i].target_hash] = graph::sampled_id(g, g_output_images[i]);
            }

            graph::execute(g, cmd);
            commit_view(g);
        }

        // the submitted outputs or the default one, at their extents; an output naming a view or target another one
        // has is dropped
        void resolve_outputs()
        {
            if (std::ranges::all_of(frame_outputs, &output_target_t::canvas))
            {
                frame_outputs.push_back(ctx.caps.headless ? output_target_t{"HeadlessOutput"_h, {1280, 720}, MAIN_VIEW}
                                                          : output_target_t{"Swapchain"_h, {}, MAIN_VIEW});
            }
            size_t kept = 0;
            for (size_t i = 0; i < frame_outputs.size(); i++)
            {
                output_target_t o = frame_outputs[i];
                if (o.target_hash == "Swapchain"_h || o.extent.width == 0 || o.extent.height == 0)
                {
                    o.extent = g_swapchain.extent;
                }
                if (o.extent.width == 0 || o.extent.height == 0) { continue; }
                const bool taken =
                    std::any_of(frame_outputs.begin(), frame_outputs.begin() + kept, [&o](const output_target_t& k)
                                { return k.view_hash == o.view_hash || k.target_hash == o.target_hash; });
                if (taken)
                {
                    if (!g_output_taken_reported)
                    {
                        TAU_LOG_ERROR("RENDERER", "Output {:#010x} names a view or target another output has: dropped",
                                      o.target_hash);
                        g_output_taken_reported = true;
                    }
                    continue;
                }
                frame_outputs[kept++] = o;
            }
            frame_outputs.resize(kept);
        }

        // the submitted views an output shows, at its extent: the main view first (MAIN_VIEW, else the frame's world's
        // first), then the frame's world's, then other worlds' (at PREVIEW); views past the globals slots are dropped
        void resolve_views(world_t& frame_world)
        {
            frame_views.clear();
            view_outputs.clear();
            view_settings.clear();
            view_worlds.clear();
            g_world_settings = settings::for_view(view_level_e::FULL);
            // the frame's world's views so far: other worlds' go after them
            size_t own = 0;
            for (const pending_view_t& p : pending_views)
            {
                const auto out = std::ranges::find(frame_outputs, p.name_hash, &output_target_t::view_hash);
                if (out == frame_outputs.end())
                {
                    if (!g_unshown_reported)
                    {
                        TAU_LOG_WARN("RENDERER", "View {:#010x} is shown by no output: not rendered", p.name_hash);
                        g_unshown_reported = true;
                    }
                    continue;
                }
                if (std::ranges::find(frame_views, p.name_hash, &render_view_t::name_hash) != frame_views.end())
                {
                    continue;
                }
                const bool main = p.name_hash == MAIN_VIEW;
                world_t* world = p.desc.world ? p.desc.world : &frame_world;
                if (main && world != &frame_world)
                {
                    if (!std::exchange(g_main_world_reported, true))
                    {
                        TAU_LOG_ERROR("RENDERER", "The main view names another world: it shows the frame's world");
                    }
                    world = &frame_world;
                }
                const bool other = world != &frame_world;
                const view_settings_t s = settings::for_view(other ? view_level_e::PREVIEW : view_level(p.name_hash));
                const size_t at = main ? 0 : other ? frame_views.size() : own;
                frame_views.insert(frame_views.begin() + at, build_view(p, out->extent, s));
                view_outputs.insert(view_outputs.begin() + at, *out);
                view_settings.insert(view_settings.begin() + at, s);
                view_worlds.insert(view_worlds.begin() + at, world);
                if (!other) { own++; }
            }

            // a jittered or upscaled view takes a second slot (its overlays' globals)
            u32 slots = 0;
            size_t kept = 0;
            for (; kept < frame_views.size(); kept++)
            {
                const u32 need = frame_views[kept].overlay_globals() ? 2u : 1u;
                if (slots + need > MAX_VIEWS_PER_FRAME) { break; }
                slots += need;
            }
            if (kept < frame_views.size() && !g_slots_reported)
            {
                TAU_LOG_ERROR("RENDERER", "{} views need more than MAX_VIEWS_PER_FRAME ({}) globals slots: {} dropped",
                              frame_views.size(), MAX_VIEWS_PER_FRAME, frame_views.size() - kept);
                g_slots_reported = true;
            }
            frame_views.resize(kept);
            view_outputs.resize(kept);
            view_settings.resize(kept);
            view_worlds.resize(kept);
            g_has_main = !view_worlds.empty() && view_worlds[0] == &frame_world;
        }

        // the frame's world, then the worlds other views show, each with its kept state
        void resolve_worlds(world_t& frame_world)
        {
            g_worlds.clear();
            view_world_index.assign(frame_views.size(), 0);
            g_worlds.push_back({.world = &frame_world, .scene = scene::of(frame_world), .state = &g_main_state});
            for (u32 i = 0; i < frame_views.size(); i++)
            {
                world_t* world = view_worlds[i];
                if (world == &frame_world) { continue; }
                const auto known = std::ranges::find(g_worlds, world, &frame_world_t::world);
                if (known != g_worlds.end())
                {
                    view_world_index[i] = static_cast<u32>(known - g_worlds.begin());
                    continue;
                }
                view_world_index[i] = static_cast<u32>(g_worlds.size());
                g_worlds.push_back({.world = world, .scene = scene::of(*world), .first_view = i});
                auto kept = std::ranges::find(g_other_states, world, &other_state_t::world);
                if (kept == g_other_states.end()) { kept = g_other_states.insert(kept, {.world = world}); }
                kept->frame = g_frame_number;
            }
            // before the pointers into it are taken
            std::erase_if(g_other_states, [](const other_state_t& o) { return o.frame != g_frame_number; });
            for (size_t i = 1; i < g_worlds.size(); i++)
            {
                g_worlds[i].state = &std::ranges::find(g_other_states, g_worlds[i].world, &other_state_t::world)->state;
            }
        }
    } // namespace

    void render(world_t& world)
    {
        ZoneScoped;
        const cpu_timers::scope_t stage(cpu_timers::stage_e::RENDER_PREP);

        pending_views.clear();
        pending_views.swap(submitted_views);

        frame_outputs.clear();
        frame_outputs.swap(submitted_outputs);
        ui_pass::begin_frame();

        // an EMA, clamped against hitches; an empty first frame counts as 60 Hz
        const f32 raw_dt = static_cast<f32>(time::get_dt());
        const f32 dt = std::clamp(raw_dt > 0.0f ? raw_dt : 1.0f / 60.0f, 1e-3f, 0.25f);
        g_dt_smooth = g_dt_smooth > 0.0f ? g_dt_smooth + (dt - g_dt_smooth) * 0.05f : dt;

        settings::refresh();
        const swapchain::present_e present = present_mode();
        if (present != g_swapchain.present && !ctx.caps.headless)
        {
            g_swapchain.present = present;
            g_swapchain.rebuild = true;
        }
        // a held image is presented first
        if (g_swapchain.rebuild && !image_acquired) { build_swapchain(); }

        u64 completed_frame = 0;
        vkGetSemaphoreCounterValue(ctx.device, ctx.timeline_semaphore, &completed_frame);
        deletion::process(completed_frame);
        material_heap::begin_frame();

        save_pipeline_cache_when_settled();

        // minimised: the last image stays up (Wayland's minimise animation shows it); one taken before the minimise
        // waits for the restore, ImGui drew nothing into this frame
        if (tau::window::minimized()) { return; }

        u32 index = acquired_index;
        if (!image_acquired && !acquire(&index))
        {
            if (g_swapchain.rebuild) { build_swapchain(); }
            return;
        }

        frame_slot_t& frame_data = ctx.frames[ctx.cur_frame];
        VkCommandBuffer cmd = frame_data.cmd;

        VkCommandBufferBeginInfo cmd_begin_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };

        renderdoc::frame_begin();
        vkBeginCommandBuffer(cmd, &cmd_begin_info);

#ifdef TAU_ENABLE_PROFILING
        TracyVkCollect(tracy_vk_ctx, cmd);
#endif
        gpu_timers::begin_frame(cmd, ctx.cur_frame);

        g_pre_rotation = swapchain::pre_rotation(g_swapchain);

        g_rebases.clear();
        std::swap(g_rebases, g_rebase_requests);
        const bool has_main =
            std::ranges::any_of(pending_views, [](const pending_view_t& p) { return p.name_hash == MAIN_VIEW; });
        if (!has_main)
        {
            const scene_camera_t* cam = scene::of(world) ? &scene::of(world)->camera : nullptr;
            if (cam && cam->valid)
            {
                if (cam->cut) { history::cut(MAIN_VIEW); }
                else if (cam->carried) { g_rebases[MAIN_VIEW] = cam->carry; }
                pending_views.push_back({
                    MAIN_VIEW,
                    {.position = cam->position,
                      .forward = cam->forward,
                      .up = cam->up,
                      .fov_deg = cam->fov_deg,
                      .z_near = cam->near_plane},
                    cam->entity_key
                });
            }
        }
        resolve_outputs();
        resolve_views(world);
        resolve_worlds(world);
        // the scene cameras' aspect next frame
        for (const output_target_t& out : frame_outputs)
        {
            if (out.view_hash != MAIN_VIEW) { continue; }
            g_logical_extent = out.target_hash == "Swapchain"_h ? g_swapchain.logical_extent : out.extent;
        }

        flat_map_t<u32>& overlay_offsets = g_overlay_offsets[ctx.cur_frame];
        overlay_offsets.clear();
        u32 overlay_slot = static_cast<u32>(frame_views.size());
        for (const render_view_t& v : frame_views)
        {
            if (v.overlay_globals()) { overlay_offsets[v.name_hash] = view_globals_offset_at(overlay_slot++); }
        }

        flat_map_t<u32>& offsets = g_view_offsets[ctx.cur_frame];
        offsets.clear();
        // no view: the first slot zeroed (passes outside the views bind it)
        if (frame_views.empty()) { *view_globals(0) = {}; }
        if (world_slot(0) == WORLD_SLOT) { *view_globals(WORLD_SLOT) = {}; }
        for (u32 view_idx = 0; view_idx < frame_views.size(); view_idx++)
        {
            offsets[frame_views[view_idx].name_hash] = view_globals_offset_at(view_idx);

            gpu::GlobalData* globals = view_globals(view_idx);
            *globals = {};
            fill_view_camera(*globals, frame_views[view_idx]);
            globals->time = static_cast<f32>(time::get_time());
        }
        // the main view's regions in the slots after the overlays': the main camera carried across their links, last
        // frame's across last frame's links (a moving link's motion)
        g_region_slots.clear();
        regions::plan(g_has_main ? frame_views[0] : render_view_t{}, g_has_main ? scene::of(world) : nullptr,
                      g_has_main ? view_settings[0] : world_settings(), MAX_VIEWS_PER_FRAME - overlay_slot,
                      g_frame_number, g_has_main ? g_rebases.find(frame_views[0].name_hash) : nullptr);
        for (const regions::region_t& r : regions::list())
        {
            const u32 slot = overlay_slot++;
            g_region_slots.push_back(slot);
            offsets[r.view_hash] = view_globals_offset_at(slot);
            gpu::GlobalData& globals = *view_globals(slot);
            globals = {};
            fill_view_camera(globals, r.view);
            const gpu::GlobalData& main = *view_globals(0);
            globals.prev_view_proj = rows_to_mat4(main.prev_view_proj) * inverse(r.prev_to_world);
            globals.prev_jitter = main.prev_jitter;
            globals.prev_camera_rel =
                transform_point(r.prev_to_world, main.camera_pos.xyz() + main.prev_camera_rel) - r.view.position;
            globals.time = static_cast<f32>(time::get_time());
        }

        tau::active_arena = &frame_data.allocator;

        inputs_t inputs;
        if (!ctx.caps.headless)
        {
            inputs.swapchain = g_swapchain.images[index];
            inputs.swapchain_view = g_swapchain.views[index];
            if (!g_swapchain.gamma_views.empty()) { inputs.swapchain_gamma_view = g_swapchain.gamma_views[index]; }
        }
        record_graph(cmd, inputs);

        cpu_timers::set(cpu_timers::stage_e::SUBMIT);
        gpu_timers::end_frame(cmd);
        vkEndCommandBuffer(cmd);

        tau::active_arena = nullptr;

        submit_and_present(cmd, frame_data, index);
        renderdoc::frame_end();

        advance_frame();
        history::collect(++g_frame_number);
        device::check_memory_counters();
        g_noise_frame++;
        image_acquired = false;
        if (g_late_acquire > 0) { g_late_acquire--; }

        if (g_swapchain.rebuild) { build_swapchain(); }
    }

    namespace
    {
        struct depth_blit_t
        {
            graph::image_h src;
            graph::image_h dst;
            bool blit;
        };

        void record_depth_blit(const graph::record_ctx_t& rc, const void* data)
        {
            const depth_blit_t& b = *static_cast<const depth_blit_t*>(data);
            const VkImage dst = graph::image(*rc.graph, b.dst);
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            if (!b.blit)
            {
                const VkClearDepthStencilValue value = {0.0f, 0};
                vkCmdClearDepthStencilImage(rc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &range);
                return;
            }
            const VkExtent2D s = graph::extent(*rc.graph, b.src);
            const VkExtent2D d = graph::extent(*rc.graph, b.dst);
            const VkImageBlit region = {
                .srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                .srcOffsets = {{0, 0, 0}, {static_cast<i32>(s.width), static_cast<i32>(s.height), 1}},
                .dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                .dstOffsets = {{0, 0, 0}, {static_cast<i32>(d.width), static_cast<i32>(d.height), 1}},
            };
            vkCmdBlitImage(rc.cmd, graph::image(*rc.graph, b.src), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);
        }

        // a view's copy this frame (output_depth)
        struct output_depth_t
        {
            u64 frame = ~0ull;
            u32 view_hash = 0;
            graph::image_h image;
        };
        std::vector<output_depth_t> g_output_depths;
    } // namespace

    graph::image_h output_depth(graph::graph_t& g, const view_targets_t& t)
    {
        if (!t.view.upscaled() || !t.scene_depth.valid()) { return t.scene_depth; }
        std::erase_if(g_output_depths, [](const output_depth_t& d) { return d.frame != g_frame_number; });
        for (const output_depth_t& d : g_output_depths)
        {
            if (d.view_hash == t.view.name_hash) { return d.image; }
        }
        static const bool blit = []
        {
            VkFormatProperties props;
            vkGetPhysicalDeviceFormatProperties(ctx.physical_device, ctx.depth_format, &props);
            constexpr VkFormatFeatureFlags NEED = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
            const bool ok = (props.optimalTilingFeatures & NEED) == NEED;
            if (!ok) { TAU_LOG_ERROR("RENDERER", "No depth blits: overlays of upscaled views are not depth-tested"); }
            return ok;
        }();
        const depth_blit_t b = {
            .src = t.scene_depth,
            .dst = graph::create_image(g, "OutputDepth",
                                       {.format = ctx.depth_format,
                                        .width = t.view.output_extent.width,
                                        .height = t.view.output_extent.height}),
            .blit = blit,
        };
        const graph::pass_h pass = graph::add_pass(g, "OutputDepth", &record_depth_blit, b);
        if (blit) { graph::use(g, pass, b.src, graph::access_e::TRANSFER_SRC); }
        graph::use(g, pass, b.dst, graph::access_e::TRANSFER_DST);
        g_output_depths.push_back({g_frame_number, t.view.name_hash, b.dst});
        return b.dst;
    }

    void use_tables(graph::graph_t& g, graph::pass_h pass, const world_targets_t& w)
    {
        for (const graph::buffer_h h : {w.tables.instances, w.tables.parts, w.tables.materials})
        {
            if (h.valid()) { graph::use(g, pass, h, graph::access_e::STORAGE_READ); }
        }
    }

    void use_region_grids(graph::graph_t& g, graph::pass_h pass, const view_targets_t& t)
    {
        for (u32 i = 0; i < t.regions.count && i < TAU_REGIONS_MAX; i++)
        {
            for (const graph::buffer_h h :
                 {t.region_grids[i].lights, t.region_grids[i].decals, t.region_grids[i].probes})
            {
                if (h.valid()) { graph::use(g, pass, h, graph::access_e::STORAGE_READ); }
            }
        }
    }

    void submit_output_target(u32 target_hash, VkExtent2D extent, u32 view_hash)
    { submitted_outputs.push_back({target_hash, extent, view_hash}); }

    void submit_canvas(u32 target_hash, VkExtent2D extent)
    {
        if (extent.width == 0 || extent.height == 0) { return; }
        submitted_outputs.push_back({target_hash, extent, target_hash, true});
    }

    u32 get_target_texture_id(u32 name_hash)
    {
        const u32* id = g_output_texture_ids.find(name_hash);
        return id ? *id : BINDLESS_NONE;
    }

    void set_view_debug_view(u32 view_name_hash, debug_view_e debug_view)
    { view_debug_views[view_name_hash] = debug_view; }

    void set_view_level(u32 view_name_hash, view_level_e level) { view_levels[view_name_hash] = level; }

    void cut_view(u32 view_name_hash) { history::cut(view_name_hash); }

    void rebase_view(u32 view_name_hash, const mat4& carry) { g_rebase_requests[view_name_hash] = carry; }

    void set_view_post_processing(u32 view_name_hash, bool enabled) { view_post_processing[view_name_hash] = enabled; }

    void set_view_ui(u32 view_name_hash, bool shown) { view_uis[view_name_hash] = shown; }

    bool view_ui(u32 view_name_hash)
    {
        const bool* shown = view_uis.find(view_name_hash);
        return !shown || *shown;
    }

    void submit_view(u32 name_hash, const view_desc_t& desc) { submitted_views.push_back({name_hash, desc, 0}); }

    f32 frame_dt() { return g_dt_smooth > 0.0f ? g_dt_smooth : 1.0f / 60.0f; }

    f32 history_dt()
    {
        // below 144 Hz the histories keep 144 Hz's frame counts: less noise for a slower response
        constexpr f32 FLOOR_HZ = 144.0f;
        return std::min(frame_dt(), 1.0f / FLOOR_HZ);
    }

    u64 frame_number() { return g_frame_number; }

    u32 noise_frame() { return g_noise_frame; }

    void restart_noise() { g_noise_frame = 0; }

    const gpu::GlobalData* find_view_globals(u32 view_name_hash)
    {
        const u32* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash);
        return offset ? reinterpret_cast<const gpu::GlobalData*>(g_globals_mapped + *offset) : nullptr;
    }

    bool find_view_globals_offset(u32 view_name_hash, u32& out)
    {
        const u32* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash);
        if (offset == nullptr) { return false; }
        out = *offset;
        return true;
    }

    bool find_overlay_globals_offset(u32 view_name_hash, u32& out)
    {
        const u32* offset = g_overlay_offsets[ctx.cur_frame].find(view_name_hash);
        if (offset == nullptr) { return find_view_globals_offset(view_name_hash, out); }
        out = *offset;
        return true;
    }

    u32 view_globals_offset(u32 view_name_hash)
    {
        const u32* offset = g_view_offsets[ctx.cur_frame].find(view_name_hash ? view_name_hash : MAIN_VIEW);
        return offset != nullptr ? *offset : view_globals_offset_at(0);
    }

    VkExtent2D logical_extent() { return g_logical_extent; }

    VkExtent2D next_extent()
    {
        const auto o = std::ranges::find(submitted_outputs, MAIN_VIEW, &output_target_t::view_hash);
        const bool sized = o != submitted_outputs.end() && o->target_hash != "Swapchain"_h && o->extent.width > 0 &&
                           o->extent.height > 0;
        return sized ? o->extent : g_logical_extent;
    }

    const fallbacks_t& fallbacks() { return g_fallbacks; }

    void write_stats(u32, stats::sink_t& out)
    {
        const graph::stats_t s = graph::stats(g_graph);
        constexpr f64 MB = 1024.0 * 1024.0;
        out.line(
            "graphs: {} passes ({} culled), {} barriers, {} transient images, {:.1f} MB of transients in {:.1f} MB of "
            "heaps, {} images created",
            s.passes, s.culled, s.barriers, s.transient_images, static_cast<f64>(s.transient_bytes) / MB,
            static_cast<f64>(s.heap_bytes) / MB, s.images_created);
    }
} // namespace tau::renderer::frame
