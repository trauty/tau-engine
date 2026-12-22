#include "fsr3.h"

#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/history.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>

namespace tau::renderer::fsr3
{
    namespace
    {
        constexpr const char* SHADER_DIR = "engine://assets/shaders/fsr3/";
        // FSR's dispatch order (ffx_fsr3upscaler.cpp), tau's reactive mask first
        enum pass_e : u32
        {
            REACTIVE,
            PREPARE_INPUTS,
            LUMA_PYRAMID,
            SHADING_CHANGE_PYRAMID,
            SHADING_CHANGE,
            PREPARE_REACTIVITY,
            LUMA_INSTABILITY,
            ACCUMULATE,
            ACCUMULATE_SHARPEN,
            RCAS,
            PASS_COUNT,
        };
        constexpr const char* PASS_FILES[PASS_COUNT] = {
            "fsr3_reactive.slang",           "fsr3_prepare_inputs.slang",
            "fsr3_luma_pyramid.slang",       "fsr3_shading_change_pyramid.slang",
            "fsr3_shading_change.slang",     "fsr3_prepare_reactivity.slang",
            "fsr3_luma_instability.slang",   "fsr3_accumulate.slang",
            "fsr3_accumulate_sharpen.slang", "fsr3_rcas.slang",
        };
        constexpr const char* PASS_ENTRIES[PASS_COUNT] = {
            "cs_fsr3_reactive",           "cs_fsr3_prepare_inputs",
            "cs_fsr3_luma_pyramid",       "cs_fsr3_shading_change_pyramid",
            "cs_fsr3_shading_change",     "cs_fsr3_prepare_reactivity",
            "cs_fsr3_luma_instability",   "cs_fsr3_accumulate",
            "cs_fsr3_accumulate_sharpen", "cs_fsr3_rcas",
        };
        constexpr const char* PASS_NAMES[PASS_COUNT] = {
            "Fsr3Reactive",   "Fsr3PrepareInputs",   "Fsr3LumaPyramid", "Fsr3ShadingChangePyramid", "Fsr3ShadingChange",
            "Fsr3Reactivity", "Fsr3LumaInstability", "Fsr3Accumulate",  "Fsr3Accumulate",           "Fsr3Rcas",
        };
        // AMD's documented generated mask (FSR 2's integration guide): a tonemapped change of 0.2 marks a pixel 0.9
        constexpr f32 REACTIVE_THRESHOLD = 0.2f;
        constexpr f32 REACTIVE_VALUE = 0.9f;
        // the pyramids' levels FSR writes (its SPD mips 0-5)
        constexpr u32 SPD_LEVELS = 6;

        pipelines::pipeline_h g_pipelines[PASS_COUNT];

        // what FSR's context keeps between dispatches, per view
        struct view_state_t
        {
            vec2 jitter;
            VkExtent2D render_size{};
            VkExtent2D upscale_size{};
            f32 frame_index = 0.0f;
            f32 jitter_phases = 0.0f;
        };
        history::view_map_t<view_state_t> g_views;

        // FSR's phase count for a ratio: 8 x (display / render)^2
        i32 phase_count(f32 ratio) { return static_cast<i32>(std::ceil(8.0f * ratio * ratio)); }

        i32 phase_count(u32 render_width, u32 display_width)
        { return phase_count(static_cast<f32>(display_width) / static_cast<f32>(std::max(render_width, 1u))); }

        f32 halton(i32 index, i32 base)
        {
            f32 f = 1.0f;
            f32 result = 0.0f;
            for (i32 i = index; i > 0;)
            {
                f /= static_cast<f32>(base);
                result += f * static_cast<f32>(i % base);
                i /= base;
            }
            return result;
        }

        struct clear_t
        {
            graph::image_h images[12];
            VkClearColorValue values[12];
            u32 count = 0;

            void add(graph::image_h h, VkClearColorValue v = {})
            {
                assert(count < std::size(images));
                images[count] = h;
                values[count] = v;
                count++;
            }
        };

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const clear_t& c = *static_cast<const clear_t*>(data);
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
            for (u32 i = 0; i < c.count; i++)
            {
                vkCmdClearColorImage(rc.cmd, graph::image(*rc.graph, c.images[i]), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     &c.values[i], 1, &range);
            }
        }

        // the frame's images, filled into the params at record time (the ids exist once the graph compiled)
        struct images_t
        {
            graph::image_h color, depth, motion, output, opaque, reactive;
            graph::image_h dilated_depth, dilated_motion, prev_nearest_depth, farthest_depth, farthest_depth_mip1;
            graph::image_h current_luma, previous_luma, luma_instability, spd_atomic, frame_info, spd_mips;
            graph::image_h shading_change, dilated_reactive, new_locks;
            graph::image_h accumulation_prev, accumulation, luma_history_prev, luma_history, history_prev, history;
        };

        struct dispatch_t
        {
            pass_e pass;
            u32 view_hash;
            u32 groups_x, groups_y;
            gpu::Fsr3Params constants;
            images_t im;
        };

        // each pass uploads the params with the frame's ids (they exist once the graph compiled)
        void record_dispatch(const graph::record_ctx_t& rc, const void* data)
        {
            const dispatch_t& p = *static_cast<const dispatch_t*>(data);
            if (!pipelines::bind(rc, g_pipelines[p.pass], frame::view_globals_offset(p.view_hash))) { return; }
            const graph::graph_t& g = *rc.graph;
            const images_t& im = p.im;
            gpu::Fsr3Params c = p.constants;
            auto s = [&](graph::image_h h) { return h.valid() ? graph::sampled_id(g, h) : TAU_BINDLESS_NONE; };
            auto u = [&](graph::image_h h) { return h.valid() ? graph::storage_id(g, h) : TAU_BINDLESS_NONE; };
            c.s_color = s(im.color);
            c.s_depth = s(im.depth);
            c.s_motion = s(im.motion);
            c.s_opaque = s(im.opaque);
            c.s_reactive = p.pass == REACTIVE ? TAU_BINDLESS_NONE : s(im.reactive);
            c.u_reactive = u(im.reactive);
            c.s_transparency = TAU_BINDLESS_NONE;
            c.u_output = u(im.output);
            c.s_dilated_depth = s(im.dilated_depth);
            c.u_dilated_depth = u(im.dilated_depth);
            c.s_dilated_motion = s(im.dilated_motion);
            c.u_dilated_motion = u(im.dilated_motion);
            c.u_prev_nearest_depth = u(im.prev_nearest_depth);
            c.s_farthest_depth = s(im.farthest_depth);
            c.u_farthest_depth = u(im.farthest_depth);
            c.s_farthest_depth_mip1 = s(im.farthest_depth_mip1);
            c.u_farthest_depth_mip1 = u(im.farthest_depth_mip1);
            c.s_current_luma = s(im.current_luma);
            c.u_current_luma = u(im.current_luma);
            c.s_previous_luma = s(im.previous_luma);
            c.s_luma_instability = s(im.luma_instability);
            c.u_luma_instability = u(im.luma_instability);
            c.u_spd_atomic = u(im.spd_atomic);
            c.s_frame_info = s(im.frame_info);
            c.u_frame_info = u(im.frame_info);
            c.s_spd_mips = s(im.spd_mips);
            c.u_spd_mip0 = graph::storage_id(g, im.spd_mips, 0);
            c.u_spd_mip1 = graph::storage_id(g, im.spd_mips, 1);
            c.u_spd_mip2 = graph::storage_id(g, im.spd_mips, 2);
            c.u_spd_mip3 = graph::storage_id(g, im.spd_mips, 3);
            c.u_spd_mip4 = graph::storage_id(g, im.spd_mips, 4);
            c.u_spd_mip5 = graph::storage_id(g, im.spd_mips, 5);
            c.s_shading_change = s(im.shading_change);
            c.u_shading_change = u(im.shading_change);
            c.s_dilated_reactive = s(im.dilated_reactive);
            c.u_dilated_reactive = u(im.dilated_reactive);
            c.u_new_locks = u(im.new_locks);
            c.s_accumulation = s(im.accumulation_prev);
            c.u_accumulation = u(im.accumulation);
            c.s_luma_history = s(im.luma_history_prev);
            c.u_luma_history = u(im.luma_history);
            c.s_history = s(im.history_prev);
            c.u_history = u(im.history);
            c.s_rcas_input = p.pass == RCAS ? s(im.history) : TAU_BINDLESS_NONE;
            pipelines::push(rc.cmd, {upload_frame_data(&c, sizeof(c)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, p.groups_x, p.groups_y, 1);
        }
    } // namespace

    void init()
    {
        for (u32 i = 0; i < PASS_COUNT; i++)
        {
            const std::string path = std::string(SHADER_DIR) + PASS_FILES[i];
            g_pipelines[i] = pipelines::find(path.c_str(), PASS_ENTRIES[i]);
        }
    }

    void shutdown()
    {
        for (pipelines::pipeline_h& p : g_pipelines) { p = {}; }
        g_views.clear();
    }

    vec2 jitter(u32 index, f32 render_scale)
    {
        // the scale's ratio (the extents' rounding aside, as the SDK's ffxFsr3GetJitterPhaseCount)
        const i32 phases = phase_count(1.0f / std::clamp(render_scale, 0.01f, 1.0f));
        const i32 i = static_cast<i32>(index % static_cast<u32>(phases)) + 1;
        return vec2(halton(i, 2) - 0.5f, halton(i, 3) - 0.5f);
    }

    graph::image_h build(graph::graph_t& g, graph::image_h hdr, const aa::view_t& view)
    {
        if (view.mode != aa_mode_e::FSR3 || !hdr.valid() || !view.motion.valid() || !view.depth.valid()) { return hdr; }
        ZoneScoped;

        const VkExtent2D render = graph::extent(g, hdr);
        const VkExtent2D upscale = view.output.width && view.output.height ? view.output : render;
        const u32 view_hash = view.history.view_hash;
        const graph::image_desc_t at_render = {.width = render.width, .height = render.height};
        const graph::image_desc_t at_half = {.width = std::max(render.width / 2, 1u),
                                             .height = std::max(render.height / 2, 1u)};
        const graph::image_desc_t at_upscale = {.width = upscale.width, .height = upscale.height};
        auto with = [](graph::image_desc_t d, VkFormat format)
        {
            d.format = format;
            return d;
        };
        constexpr VkImageUsageFlags PERSISTENT_USAGE =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        auto pair = [&](const char* name, graph::image_desc_t d, VkFormat format)
        {
            d.format = format;
            d.usage = PERSISTENT_USAGE;
            return history::persistent_pair(g, view.history, name, d);
        };

        // FSR's histories: the colour | lock at the upscale size, the rest at the render size
        const history::pair_t history = pair("Fsr3History", at_upscale, VK_FORMAT_R16G16B16A16_SFLOAT);
        const history::pair_t accumulation = pair("Fsr3Accumulation", at_render, VK_FORMAT_R8_UNORM);
        const history::pair_t luma = pair("Fsr3Luma", at_render, VK_FORMAT_R16_SFLOAT);
        const history::pair_t luma_history = pair("Fsr3LumaHistory", at_render, VK_FORMAT_R16G16B16A16_SFLOAT);
        graph::image_desc_t info_desc = {.format = VK_FORMAT_R32G32B32A32_SFLOAT, .width = 1, .height = 1};
        info_desc.usage = PERSISTENT_USAGE;
        const graph::image_h frame_info = graph::persistent_image(g, "Fsr3FrameInfo", info_desc, view_hash);

        // FSR resets on its first dispatch and on the caller's reset: here every pair must hold last frame's
        view_state_t& state = g_views.get(view_hash);
        const bool reset = !history.valid || !accumulation.valid || !luma.valid || !luma_history.valid ||
                           graph::restarted(g, frame_info) || state.render_size.width != render.width ||
                           state.render_size.height != render.height || state.upscale_size.width != upscale.width ||
                           state.upscale_size.height != upscale.height;

        images_t im;
        im.color = hdr;
        im.depth = view.depth;
        im.motion = view.motion;
        // transparent surfaces drew: the reactive mask where they changed the image
        if (view.opaque.valid())
        {
            im.opaque = view.opaque;
            im.reactive = graph::create_image(g, "Fsr3ReactiveMask", with(at_render, VK_FORMAT_R8_UNORM));
        }
        im.output = graph::create_image(g, "Fsr3Output", with(at_upscale, VK_FORMAT_R16G16B16A16_SFLOAT));
        im.dilated_depth = graph::create_image(g, "Fsr3DilatedDepth", with(at_render, VK_FORMAT_R32_SFLOAT));
        im.dilated_motion = graph::create_image(g, "Fsr3DilatedMotion", with(at_render, VK_FORMAT_R16G16_SFLOAT));
        im.prev_nearest_depth = graph::create_image(g, "Fsr3PrevNearestDepth", with(at_render, VK_FORMAT_R32_UINT));
        im.farthest_depth = graph::create_image(g, "Fsr3FarthestDepth", with(at_render, VK_FORMAT_R16_SFLOAT));
        im.farthest_depth_mip1 = graph::create_image(g, "Fsr3FarthestDepthMip1", with(at_half, VK_FORMAT_R16_SFLOAT));
        im.luma_instability = graph::create_image(g, "Fsr3LumaInstability", with(at_render, VK_FORMAT_R16_SFLOAT));
        im.spd_atomic =
            graph::create_image(g, "Fsr3SpdAtomic", {.format = VK_FORMAT_R32_UINT, .width = 1, .height = 1});
        graph::image_desc_t mips_desc = with(at_half, VK_FORMAT_R16G16_SFLOAT);
        mips_desc.mips = SPD_LEVELS;
        im.spd_mips = graph::create_image(g, "Fsr3SpdMips", mips_desc);
        im.shading_change = graph::create_image(g, "Fsr3ShadingChange", with(at_half, VK_FORMAT_R8_UNORM));
        im.dilated_reactive = graph::create_image(g, "Fsr3DilatedReactive", with(at_render, VK_FORMAT_R8G8B8A8_UNORM));
        // the accumulation reads a pixel's lock and zeroes it: zero before the reactivity marks new ones
        im.new_locks = graph::create_image(g, "Fsr3NewLocks", with(at_upscale, VK_FORMAT_R8_UNORM));
        im.frame_info = frame_info;
        im.current_luma = luma.current;
        im.previous_luma = luma.previous;
        im.accumulation_prev = accumulation.previous;
        im.accumulation = accumulation.current;
        im.luma_history_prev = luma_history.previous;
        im.luma_history = luma_history.current;
        im.history_prev = history.previous;
        im.history = history.current;

        // FSR's constants (fsr3upscalerDispatch)
        gpu::Fsr3Params c = {};
        c.render_size = {render.width, render.height};
        c.prev_render_size = reset ? c.render_size : gpu::uint2{state.render_size.width, state.render_size.height};
        c.upscale_size = {upscale.width, upscale.height};
        c.prev_upscale_size = reset ? c.upscale_size : gpu::uint2{state.upscale_size.width, state.upscale_size.height};
        c.max_render_size = c.render_size;
        c.max_upscale_size = c.upscale_size;
        // reverse Z, no far plane: view depth = near / device depth
        c.device_to_view_depth = vec4(-FLT_EPSILON, view.z_near, view.tan_half_fov.x, view.tan_half_fov.y);
        c.jitter = view.jitter;
        c.prev_jitter = reset ? view.jitter : state.jitter;
        // tau's motion is the uv offset to last frame already
        c.motion_vector_scale = vec2(1.0f, 1.0f);
        c.downscale_factor = vec2(static_cast<f32>(render.width) / static_cast<f32>(upscale.width),
                                  static_cast<f32>(render.height) / static_cast<f32>(upscale.height));
        c.motion_vector_jitter_cancellation = vec2(0.0f, 0.0f);
        c.tan_half_fov = view.tan_half_fov.x;
        const i32 phases = phase_count(render.width, upscale.width);
        if (reset || state.jitter_phases == 0.0f) { state.jitter_phases = static_cast<f32>(phases); }
        else if (static_cast<f32>(phases) > state.jitter_phases) { state.jitter_phases += 1.0f; }
        else if (static_cast<f32>(phases) < state.jitter_phases) { state.jitter_phases -= 1.0f; }
        c.jitter_sequence_length = state.jitter_phases;
        c.delta_time = std::clamp(frame::history_dt(), 0.0f, 1.0f);
        // tau's units are metres
        c.view_space_to_meters = 1.0f;
        state.frame_index = reset ? 0.0f : state.frame_index + 1.0f;
        c.frame_index = state.frame_index;
        c.velocity_factor = 1.0f;
        c.reactiveness_scale = 1.0f;
        c.shading_change_scale = 1.0f;
        c.accumulation_added_per_frame = 1.0f / 3.0f;
        c.min_disocclusion_accumulation = -1.0f / 3.0f;
        c.reactive_threshold = REACTIVE_THRESHOLD;
        c.reactive_value = REACTIVE_VALUE;
        c.covered = view.coverage.valid() ? 1u : 0u;
        // RCAS from the accumulation's colour into the output: FsrRcasCon's exp2(-stops) is the setting
        const f32 sharpness = std::clamp(view.sharpness, 0.0f, 1.0f);
        const bool sharpen = sharpness > 0.0f;
        c.rcas_sharpness = sharpness;
        // ffxSpdSetup over the render rect: 64x64 pixels a group, levels up to log2 of the larger side (12 at most)
        const u32 spd_x = (render.width + 63) / 64;
        const u32 spd_y = (render.height + 63) / 64;
        c.spd_work_groups = spd_x * spd_y;
        c.spd_mips = static_cast<u32>(
            std::min(std::floor(std::log2(static_cast<f32>(std::max(render.width, render.height)))), 12.0f));
        c.spd_work_group_offset = {0, 0};

        state.jitter = view.jitter;
        state.render_size = render;
        state.upscale_size = upscale;

        // the clears FSR schedules: every frame the nearest depth (reverse Z: 0), the counter and the pyramid; on a
        // reset the histories it reads (the pairs' previous halves start undefined) and the frame info
        clear_t clears;
        clears.add(im.prev_nearest_depth);
        clears.add(im.spd_atomic);
        clears.add(im.spd_mips);
        clears.add(im.new_locks);
        if (reset)
        {
            clears.add(im.accumulation_prev);
            clears.add(im.previous_luma);
            clears.add(im.luma_history_prev);
            clears.add(im.history_prev);
            VkClearColorValue info = {};
            info.float32[0] = -1.0f;
            info.float32[1] = 1.0f;
            clears.add(im.frame_info, info);
        }
        const graph::pass_h clear_pass = graph::add_pass(g, "Fsr3Clear", &record_clear, clears);
        for (u32 i = 0; i < clears.count; i++)
        {
            graph::use(g, clear_pass, clears.images[i], graph::access_e::TRANSFER_DST);
        }

        using access_e = graph::access_e;
        auto dispatch = [&](pass_e pass, u32 groups_x, u32 groups_y)
        {
            return graph::add_pass(g, PASS_NAMES[pass], &record_dispatch,
                                   dispatch_t{pass, view_hash, groups_x, groups_y, c, im});
        };
        const u32 src_x = (render.width + 7) / 8;
        const u32 src_y = (render.height + 7) / 8;
        const u32 dst_x = (upscale.width + 7) / 8;
        const u32 dst_y = (upscale.height + 7) / 8;
        const u32 half_x = (render.width / 2 + 7) / 8;
        const u32 half_y = (render.height / 2 + 7) / 8;

        graph::pass_h p;
        if (im.reactive.valid())
        {
            p = dispatch(REACTIVE, src_x, src_y);
            graph::use(g, p, im.opaque, access_e::SAMPLED);
            graph::use(g, p, im.color, access_e::SAMPLED);
            graph::use(g, p, im.reactive, access_e::STORAGE_WRITE);
        }

        p = dispatch(PREPARE_INPUTS, src_x, src_y);
        graph::use(g, p, im.color, access_e::SAMPLED);
        graph::use(g, p, im.depth, access_e::SAMPLED);
        graph::use(g, p, im.motion, access_e::SAMPLED);
        graph::use(g, p, im.dilated_motion, access_e::STORAGE_WRITE);
        graph::use(g, p, im.dilated_depth, access_e::STORAGE_WRITE);
        graph::use(g, p, im.prev_nearest_depth, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.farthest_depth, access_e::STORAGE_WRITE);
        graph::use(g, p, im.current_luma, access_e::STORAGE_WRITE);

        p = dispatch(LUMA_PYRAMID, spd_x, spd_y);
        graph::use(g, p, im.current_luma, access_e::SAMPLED);
        graph::use(g, p, im.farthest_depth, access_e::SAMPLED);
        graph::use(g, p, im.spd_atomic, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.frame_info, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.spd_mips, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.farthest_depth_mip1, access_e::STORAGE_WRITE);

        p = dispatch(SHADING_CHANGE_PYRAMID, spd_x, spd_y);
        graph::use(g, p, im.current_luma, access_e::SAMPLED);
        graph::use(g, p, im.previous_luma, access_e::SAMPLED);
        graph::use(g, p, im.dilated_motion, access_e::SAMPLED);
        graph::use(g, p, im.spd_atomic, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.spd_mips, access_e::STORAGE_READ_WRITE);

        p = dispatch(SHADING_CHANGE, half_x, half_y);
        graph::use(g, p, im.spd_mips, access_e::SAMPLED);
        graph::use(g, p, im.shading_change, access_e::STORAGE_WRITE);

        p = dispatch(PREPARE_REACTIVITY, src_x, src_y);
        if (im.reactive.valid()) { graph::use(g, p, im.reactive, access_e::SAMPLED); }
        graph::use(g, p, im.prev_nearest_depth, access_e::STORAGE_READ);
        graph::use(g, p, im.dilated_motion, access_e::SAMPLED);
        graph::use(g, p, im.dilated_depth, access_e::SAMPLED);
        graph::use(g, p, im.accumulation_prev, access_e::SAMPLED);
        graph::use(g, p, im.shading_change, access_e::SAMPLED);
        graph::use(g, p, im.current_luma, access_e::SAMPLED);
        graph::use(g, p, im.dilated_reactive, access_e::STORAGE_WRITE);
        graph::use(g, p, im.new_locks, access_e::STORAGE_READ_WRITE);
        graph::use(g, p, im.accumulation, access_e::STORAGE_WRITE);

        p = dispatch(LUMA_INSTABILITY, src_x, src_y);
        graph::use(g, p, im.dilated_reactive, access_e::SAMPLED);
        graph::use(g, p, im.dilated_motion, access_e::SAMPLED);
        graph::use(g, p, im.frame_info, access_e::SAMPLED);
        graph::use(g, p, im.luma_history_prev, access_e::SAMPLED);
        graph::use(g, p, im.farthest_depth_mip1, access_e::SAMPLED);
        graph::use(g, p, im.current_luma, access_e::SAMPLED);
        graph::use(g, p, im.luma_history, access_e::STORAGE_WRITE);
        graph::use(g, p, im.luma_instability, access_e::STORAGE_WRITE);

        p = dispatch(sharpen ? ACCUMULATE_SHARPEN : ACCUMULATE, dst_x, dst_y);
        graph::use(g, p, im.color, access_e::SAMPLED);
        graph::use(g, p, im.dilated_reactive, access_e::SAMPLED);
        graph::use(g, p, im.dilated_motion, access_e::SAMPLED);
        graph::use(g, p, im.history_prev, access_e::SAMPLED);
        graph::use(g, p, im.farthest_depth_mip1, access_e::SAMPLED);
        graph::use(g, p, im.current_luma, access_e::SAMPLED);
        graph::use(g, p, im.luma_instability, access_e::SAMPLED);
        graph::use(g, p, im.history, access_e::STORAGE_WRITE);
        if (!sharpen) { graph::use(g, p, im.output, access_e::STORAGE_WRITE); }
        graph::use(g, p, im.new_locks, access_e::STORAGE_READ_WRITE);

        if (sharpen)
        {
            p = dispatch(RCAS, (upscale.width + 15) / 16, (upscale.height + 15) / 16);
            graph::use(g, p, im.history, access_e::SAMPLED);
            graph::use(g, p, im.output, access_e::STORAGE_WRITE);
        }

        return im.output;
    }
} // namespace tau::renderer::fsr3
