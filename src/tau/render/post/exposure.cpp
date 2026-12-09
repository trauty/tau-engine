#include "exposure.h"

#include "tau/hash.h"
#include "tau/render/history.h"
#include "tau/render/measure.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

namespace tau::renderer::exposure
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/exposure.slang";
        constexpr const char* STATE_NAME = "ExposureState";
        constexpr VkDeviceSize STATE_BYTES = sizeof(gpu::ExposureState);

        static_assert(sizeof(gpu::ExposureState::bins) == TAU_EXPOSURE_BINS * 4);
        static_assert(offsetof(gpu::ExposureState, bins) == TAU_EXPOSURE_BINS_OFFSET);
        static_assert(sizeof(stats_t::bins) == sizeof(gpu::ExposureState::bins));
        static_assert(offsetof(gpu::GlobalData, prev_exposure) == offsetof(gpu::GlobalData, exposure) + 4);
        static_assert(offsetof(gpu::ExposureState, used) == offsetof(gpu::ExposureState, next) + 4);

        enum class kind_e : u8_t
        {
            HISTOGRAM,
            ADAPT,
            RESCALE,
            LUMINANCE,
        };

        struct readback_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            const gpu::ExposureState* mapped = nullptr;
            bool pending = false;
            gpu::ExposureParams params = {};
            u32_t epoch = 0;
        };

        // a view's passes this frame, until commit
        struct commit_t
        {
            bool pending = false;
            bool restart = false;
            u32_t slot = 0;
            graph::pass_h apply;
            graph::pass_h clear;
            graph::pass_h histogram;
            graph::pass_h adapt;
            graph::pass_h rescale;
            graph::pass_h readback;
        };

        // a view's: from begin() to build() (to rescale() for a restart), its passes until commit
        struct view_t
        {
            u32_t view_hash = 0;
            bool valid = false;
            bool restart = false;
            // the frame's main view: read back (stats, values_t.latest)
            bool main = false;
            // a metered restart: rescale() brings the HDR after the anti-aliasing to the snapped exposure
            bool rescale = false;
            graph::buffer_h state;
            gpu::ExposureParams params = {};
            commit_t commit;
            // a frame left the state between frames: the next begin restarts
            bool left = false;
        };

        // the view's globals and its overlays' copy
        struct copy_pass_t
        {
            graph::buffer_h state;
            VkBuffer globals = VK_NULL_HANDLE;
            u32_t count = 0;
            u32_t offsets[2] = {};
        };

        struct clear_pass_t
        {
            graph::buffer_h state;
            bool all = false;
        };

        struct compute_pass_t
        {
            graph::buffer_h state;
            graph::image_h hdr;
            graph::image_h out;
            gpu::ExposureParams params = {};
            u32_t view_hash = 0;
            kind_e kind = kind_e::ADAPT;
        };

        struct readback_pass_t
        {
            graph::buffer_h state;
            u32_t slot = 0;
        };

        pipelines::pipeline_h g_histogram;
        pipelines::pipeline_h g_adapt;
        pipelines::pipeline_h g_rescale;
        pipelines::pipeline_h g_luminance;
        history::view_map_t<view_t> g_views;
        readback_t g_readback[MAX_FRAMES_IN_FLIGHT];
        stats_t g_stats;
        // values_t.latest; readbacks from before the main view's last restart or change are left out
        f32 g_latest = 0.0f;
        u32_t g_epoch = 0;
        u32_t g_latest_view = 0;

        u32_t state_key(u32_t view_hash) { return (view_hash ^ (hash_string(STATE_NAME) * 0x9E3779B1u)) | 1u; }

        // 2^compensation / (1.2 x 2^EV100), the saturation based sensitivity
        f32 from_ev100(f32 ev100, f32 compensation) { return std::exp2(compensation) / (1.2f * std::exp2(ev100)); }

        gpu::ExposureParams params_of(const view_profile_t& profile, bool restart)
        {
            const view_exposure_t& e = profile.exposure;
            gpu::ExposureParams p = {};
            const f32 pinned = measure::get().exposure_mult;
            const bool is_auto = pinned <= 0.0f && e.mode == exposure_mode_e::AUTO;
            p.min_ev100 = std::min(e.min_ev100, e.max_ev100);
            p.max_ev100 = std::max(e.min_ev100, e.max_ev100);
            p.meter_low = std::clamp(e.meter_low * 0.01f, 0.0f, 1.0f);
            p.meter_high = std::clamp(e.meter_high * 0.01f, p.meter_low, 1.0f);
            p.speed_bright = std::max(e.adapt_to_bright, 0.0f);
            p.speed_dark = std::max(e.adapt_to_dark, 0.0f);
            p.compensation = e.compensation;
            // a pinned history rate pins the adaptation too
            p.dt = measure::get().history_rate > 0.0f ? frame::history_dt() : frame::frame_dt();
            if (pinned > 0.0f)
            {
                p.fixed = pinned;
                p.start_ev100 = -std::log2(1.2f * pinned);
            }
            else
            {
                p.start_ev100 = is_auto ? std::clamp(e.ev100, p.min_ev100, p.max_ev100) : e.ev100;
                p.fixed = from_ev100(e.ev100, e.compensation);
            }
            p.flags = (is_auto ? TAU_EXPOSURE_AUTO : 0u) | (restart ? TAU_EXPOSURE_RESTART : 0u);
            return p;
        }

        // next and used into the view's exposure and prev_exposure, before any pass reads them
        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_pass_t& c = *static_cast<const copy_pass_t*>(data);
            VkBufferCopy regions[2];
            for (u32_t i = 0; i < c.count; i++)
            {
                regions[i] = {.srcOffset = offsetof(gpu::ExposureState, next),
                              .dstOffset = c.offsets[i] + offsetof(gpu::GlobalData, exposure),
                              .size = 2 * sizeof(f32)};
            }
            vkCmdCopyBuffer(rc.cmd, graph::buffer(*rc.graph, c.state), c.globals, c.count, regions);
            // the globals are outside the graph
            const VkMemoryBarrier2 barrier = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
            };
            const VkDependencyInfo dependency = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1,
                .pMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(rc.cmd, &dependency);
        }

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const clear_pass_t& c = *static_cast<const clear_pass_t*>(data);
            const VkBuffer state = graph::buffer(*rc.graph, c.state);
            if (c.all) { vkCmdFillBuffer(rc.cmd, state, 0, STATE_BYTES, 0); }
            else
            {
                vkCmdFillBuffer(rc.cmd, state, TAU_EXPOSURE_BINS_OFFSET, TAU_EXPOSURE_BINS * 4, 0);
            }
        }

        void record_compute(const graph::record_ctx_t& rc, const void* data)
        {
            const compute_pass_t& c = *static_cast<const compute_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::ExposureParams p = c.params;
            p.state = graph::address(g, c.state);
            p.hdr = c.hdr.valid() ? graph::sampled_id(g, c.hdr) : 0u;
            p.out = c.out.valid() ? graph::storage_id(g, c.out) : 0u;
            pipelines::pipeline_h pipeline = g_adapt;
            switch (c.kind)
            {
            case kind_e::HISTOGRAM: pipeline = g_histogram; break;
            case kind_e::ADAPT: pipeline = g_adapt; break;
            case kind_e::RESCALE: pipeline = g_rescale; break;
            case kind_e::LUMINANCE: pipeline = g_luminance; break;
            }
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(c.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            if (c.kind == kind_e::ADAPT)
            {
                vkCmdDispatch(rc.cmd, 1, 1, 1);
                return;
            }
            const VkExtent2D extent = graph::extent(g, c.hdr);
            // the histogram: a 2x2 block per thread
            const u32_t side = c.kind == kind_e::HISTOGRAM ? 32u : 8u;
            vkCmdDispatch(rc.cmd, (extent.width + side - 1) / side, (extent.height + side - 1) / side, 1);
        }

        void record_readback(const graph::record_ctx_t& rc, const void* data)
        {
            const readback_pass_t& r = *static_cast<const readback_pass_t*>(data);
            const VkBufferCopy region = {0, 0, STATE_BYTES};
            vkCmdCopyBuffer(rc.cmd, graph::buffer(*rc.graph, r.state), g_readback[r.slot].buffer, 1, &region);
        }

        // the completed frame that used this slot last
        void collect(u32_t slot)
        {
            readback_t& r = g_readback[slot];
            if (!r.pending) { return; }
            r.pending = false;
            const gpu::ExposureState& s = *r.mapped;
            g_stats.valid = true;
            g_stats.is_auto = (r.params.flags & TAU_EXPOSURE_AUTO) != 0u;
            g_stats.exposure = s.next;
            g_stats.ev100 = s.ev100;
            g_stats.target = s.target;
            g_stats.min_ev100 = r.params.min_ev100;
            g_stats.max_ev100 = r.params.max_ev100;
            g_stats.meter_low = r.params.meter_low;
            g_stats.meter_high = r.params.meter_high;
            g_stats.samples = s.samples;
            std::memcpy(g_stats.bins, s.bins, sizeof(g_stats.bins));
            if (r.epoch == g_epoch) { g_latest = s.next; }
        }

        compute_pass_t compute_pass(const view_t& vs, graph::image_h hdr, graph::image_h out, kind_e kind)
        { return {vs.state, hdr, out, vs.params, vs.view_hash, kind}; }

        // hdr's size, written by a compute pass and sampled after
        graph::image_h create_like(graph::graph_t& g, const char* name, graph::image_h hdr)
        {
            const VkExtent2D extent = graph::extent(g, hdr);
            return graph::create_image(g, name,
                                       {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                        .width = extent.width,
                                        .height = extent.height,
                                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        }
    } // namespace

    void init()
    {
        g_histogram = pipelines::find(SHADER_PATH, "cs_exposure_histogram");
        g_adapt = pipelines::find(SHADER_PATH, "cs_exposure_adapt");
        g_rescale = pipelines::find(SHADER_PATH, "cs_exposure_rescale");
        g_luminance = pipelines::find(SHADER_PATH, "cs_exposure_luminance");
        for (readback_t& r : g_readback)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = STATE_BYTES,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            const VmaAllocationCreateInfo alloc = {
                .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                .usage = VMA_MEMORY_USAGE_AUTO,
                .requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };
            VmaAllocationInfo out;
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &r.buffer, &r.allocation, &out));
            device::name_allocation(r.allocation, "readback: exposure");
            r.mapped = static_cast<const gpu::ExposureState*>(out.pMappedData);
        }
    }

    void shutdown()
    {
        for (readback_t& r : g_readback)
        {
            if (r.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(ctx.allocator, r.buffer, r.allocation); }
            r = {};
        }
        g_histogram = {};
        g_adapt = {};
        g_rescale = {};
        g_luminance = {};
        g_views.clear();
        g_stats = {};
        g_latest = 0.0f;
        g_latest_view = 0;
    }

    values_t begin(graph::graph_t& g, u32_t view_hash, bool main, const view_profile_t& profile, bool restart,
                   VkBuffer globals, std::span<const u32_t> offsets)
    {
        if (main) { collect(g.frame_slot); }
        view_t& vs = g_views.get(view_hash);
        const u32_t key = state_key(view_hash);
        // freed while unused, or left between frames: nothing to continue from
        restart = restart || !graph::persistent_alive(g, STATE_NAME, key) || vs.left;
        vs = {.view_hash = view_hash, .valid = true, .restart = restart, .main = main};
        vs.commit = {.pending = true, .restart = restart, .slot = g.frame_slot};
        vs.state = graph::persistent_buffer(g, STATE_NAME, {STATE_BYTES}, key);
        vs.params = params_of(profile, restart);

        const gpu::ExposureParams& p = vs.params;
        const f32 start = (p.flags & TAU_EXPOSURE_AUTO) != 0u ? from_ev100(p.start_ev100, p.compensation) : p.fixed;
        if (main)
        {
            if (restart || view_hash != g_latest_view)
            {
                g_epoch++;
                g_latest_view = view_hash;
            }
            // another view without a restart keeps the last value until its own arrives
            if (restart || !(g_latest > 0.0f)) { g_latest = start; }
        }
        if (!restart && !offsets.empty())
        {
            copy_pass_t copy = {.state = vs.state, .globals = globals};
            copy.count = static_cast<u32_t>(std::min<std::size_t>(offsets.size(), std::size(copy.offsets)));
            std::copy_n(offsets.begin(), copy.count, copy.offsets);
            vs.commit.apply = graph::add_pass(g, "ExposureApply", &record_copy, copy, graph::PASS_SIDE_EFFECT);
            graph::use(g, vs.commit.apply, vs.state, graph::access_e::TRANSFER_SRC);
        }

        vs.commit.clear = graph::add_pass(g, "ExposureClear", &record_clear, clear_pass_t{vs.state, restart});
        graph::use(g, vs.commit.clear, vs.state, graph::access_e::TRANSFER_DST);
        return {start, start, main ? g_latest : start};
    }

    void build(graph::graph_t& g, frame::view_targets_t& t, bool measure, bool luminance)
    {
        view_t* found = g_views.find(t.view.name_hash);
        if (!found || !found->valid) { return; }
        view_t& vs = *found;
        vs.valid = false;
        using graph::access_e;

        measure = measure && (vs.params.flags & TAU_EXPOSURE_AUTO) != 0u && t.scene_color.valid();
        if (measure)
        {
            vs.params.flags |= TAU_EXPOSURE_MEASURED;
            vs.commit.histogram = graph::add_pass(g, "ExposureHistogram", &record_compute,
                                                  compute_pass(vs, t.scene_color, {}, kind_e::HISTOGRAM));
            graph::use(g, vs.commit.histogram, t.scene_color, access_e::SAMPLED);
            graph::use(g, vs.commit.histogram, vs.state, access_e::STORAGE_READ_WRITE);
        }

        vs.commit.adapt = graph::add_pass(g, "ExposureAdapt", &record_compute, compute_pass(vs, {}, {}, kind_e::ADAPT));
        graph::use(g, vs.commit.adapt, vs.state, access_e::STORAGE_READ_WRITE);
        graph::pass_h pass;
        vs.rescale = measure && vs.restart;

        if (luminance && t.scene_color.valid())
        {
            const graph::image_h out = create_like(g, "ExposureLuminance", t.scene_color);
            pass = graph::add_pass(g, "ExposureLuminanceView", &record_compute,
                                   compute_pass(vs, t.scene_color, out, kind_e::LUMINANCE));
            graph::use(g, pass, t.scene_color, access_e::SAMPLED);
            graph::use(g, pass, out, access_e::STORAGE_WRITE);
            t.scene_color = out;
        }

        if (!vs.main) { return; }
        readback_t& r = g_readback[g.frame_slot];
        r.pending = true;
        r.params = vs.params;
        r.epoch = g_epoch;
        vs.commit.readback = graph::add_pass(g, "ExposureReadback", &record_readback,
                                             readback_pass_t{vs.state, g.frame_slot}, graph::PASS_SIDE_EFFECT);
        graph::use(g, vs.commit.readback, vs.state, access_e::TRANSFER_SRC);
    }

    graph::image_h rescale(graph::graph_t& g, u32_t view_hash, graph::image_h hdr)
    {
        view_t* vs = g_views.find(view_hash);
        if (!vs || !std::exchange(vs->rescale, false) || !hdr.valid()) { return hdr; }
        const graph::image_h out = create_like(g, "ExposureRestart", hdr);
        vs->commit.rescale =
            graph::add_pass(g, "ExposureRescale", &record_compute, compute_pass(*vs, hdr, out, kind_e::RESCALE));
        graph::use(g, vs->commit.rescale, hdr, graph::access_e::SAMPLED);
        graph::use(g, vs->commit.rescale, out, graph::access_e::STORAGE_WRITE);
        graph::use(g, vs->commit.rescale, vs->state, graph::access_e::STORAGE_READ);
        return out;
    }

    void commit(const graph::graph_t& g)
    {
        g_views.for_each(
            [&g](view_t& vs)
            {
                if (!vs.commit.pending) { return; }
                const commit_t c = std::exchange(vs.commit, {});
                vs.valid = false;
                vs.rescale = false;
                if (c.readback.valid() && graph::failed(g, c.readback)) { g_readback[c.slot].pending = false; }
                // nothing ran: as if the frame had not been, a restart still to come; some ran and one failed: the
                // state is left between frames
                vs.left = !g.executed ? c.restart
                                      : graph::failed(g, c.apply) || graph::failed(g, c.clear) ||
                                            graph::failed(g, c.histogram) || graph::failed(g, c.adapt) ||
                                            graph::failed(g, c.rescale);
            });
    }

    const stats_t& stats() { return g_stats; }
} // namespace tau::renderer::exposure
