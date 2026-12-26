#include "geometry_cull.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/history.h"
#include "tau/render/hiz.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace tau::renderer::geometry_cull
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/geometry_cull.slang";
        constexpr u32 GROUP = TAU_CULL_GROUP;
        // the visibility id keeps 25 bits for the cluster
        constexpr u32 MAX_CLUSTERS = 1u << (32 - TAU_MESHLET_TRIANGLE_BITS);
        // the counters' head (batches, waiting lists, dispatch args, stats), read back for the stats
        constexpr u32 READBACK_WORDS = TAU_CC_VISIBLE;

        struct stats_t
        {
            bool valid = false;
            // off: only the overflow word and the capacity
            bool counted = false;
            u32 instances[2] = {};
            u32 clusters[2] = {};
            u32 triangles[2] = {};
            // phase 0's Hi-Z held them back
            u32 occluded_instances = 0;
            u32 occluded_clusters = 0;
            u32 overflow = 0;
            // the ordered appends' look-back: polls that waited for the group before, the most in one look-back; the
            // most since the view's start (a forward-progress check across vendors)
            u32 waits = 0;
            u32 wait_max = 0;
            u32 wait_max_run = 0;
            // the cluster array's size
            u32 capacity = 0;
            bool frozen = false;
        };

        // what a frame's copy does not hold
        struct copy_meta_t
        {
            u32 capacity = 0;
            bool frozen = false;
            bool counted = false;
        };

        struct view_state_t
        {
            u32 hash = 0;
            std::string lods_name;
            std::string hiz_name;
            // what the persistent resources hold
            u64 generation = 0;
            VkExtent2D hiz_extent{};
            bool hiz_valid = false;
            u32 lod_slots = 0;
            bool lods_valid = false;
            // frozen culling: the camera of the first frozen frame, whose Hi-Z is built once more and then kept
            bool frozen = false;
            gpu::CullParams frozen_camera{};
            // this frame's LODs and Hi-Z, until commit
            graph::buffer_h lods_written;
            graph::image_h hiz_written;
            // the counters' head per frame (screen views)
            readback::persistent_t readback;
            copy_meta_t meta[MAX_FRAMES_IN_FLIGHT];
            stats_t stats;
        };

        // what a pass needs to resolve the parameters' addresses
        struct buffers_t
        {
            graph::buffer_h counters;
            graph::buffer_h batches;
            graph::buffer_h occluded_instances;
            graph::buffer_h occluded_clusters;
            graph::buffer_h clusters;
            graph::buffer_h lods;
            graph::buffer_h records;
            graph::image_h hiz;
            graph::buffer_h lights;
            graph::buffer_h order;
        };

        struct dispatch_t
        {
            gpu::CullParams params{};
            pipelines::pipeline_h pipeline;
            buffers_t buffers;
            u32 custom = 0;
            u32 view_hash = 0;
            u32 cascade = 0;
            // skipped when the u32 at predicate_offset is 0
            graph::buffer_h predicate;
            u32 predicate_offset = 0;
            // direct when indirect_offset < 0
            u32 groups_x = 0;
            u32 groups_y = 1;
            i32 indirect_offset = -1;
        };

        struct hiz_pass_t
        {
            graph::image_h hiz;
            graph::image_h depth;
            u32 mips = 0;
            VkExtent2D extent{};
            u32 view_hash = 0;
            bool keep = false;
            graph::buffer_h predicate;
            u32 predicate_offset = 0;
        };

        struct stats_pass_t
        {
            graph::buffer_h counters;
            const readback::persistent_t* readback = nullptr;
        };

        pipelines::pipeline_h g_instances;
        pipelines::pipeline_h g_clusters;
        pipelines::pipeline_h g_occluded;
        pipelines::pipeline_h g_args;
        u32 g_max_dispatch = 65535;
        u32 g_max_mesh_groups = 65535;
        history::view_map_t<view_state_t> g_views;
        bool g_overflow_reported = false;
        bool g_capacity_reported = false;

        view_state_t& view_state(u32 hash)
        {
            view_state_t& v = g_views.get(hash);
            if (v.lods_name.empty())
            {
                v.hash = hash;
                char suffix[16];
                std::snprintf(suffix, sizeof(suffix), "%08x", hash);
                v.lods_name = std::string("CullLods_") + suffix;
                v.hiz_name = std::string("HiZ_") + suffix;
            }
            return v;
        }

        void record_dispatch(const graph::record_ctx_t& rc, const void* data)
        {
            const dispatch_t& d = *static_cast<const dispatch_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const auto address = [&](graph::buffer_h h) { return h.valid() ? graph::address(g, h) : 0; };
            gpu::CullParams p = d.params;
            p.cull = address(d.buffers.records);
            p.counters = address(d.buffers.counters);
            p.batches = address(d.buffers.batches);
            p.occluded_instances = address(d.buffers.occluded_instances);
            p.occluded_clusters = address(d.buffers.occluded_clusters);
            p.clusters = address(d.buffers.clusters);
            p.lods = address(d.buffers.lods);
            p.hiz = graph::sampled_id(g, d.buffers.hiz);
            p.lights = address(d.buffers.lights);
            p.order = address(d.buffers.order);
            p.cascade = d.cascade;

            if (!pipelines::bind(rc, d.pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, d.custom, 0});
            if (d.predicate.valid())
            {
                const VkConditionalRenderingBeginInfoEXT cond = {
                    .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                    .buffer = graph::buffer(g, d.predicate),
                    .offset = d.predicate_offset,
                };
                vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
            }
            if (d.indirect_offset >= 0)
            {
                vkCmdDispatchIndirect(rc.cmd, graph::buffer(g, d.buffers.counters),
                                      static_cast<VkDeviceSize>(d.indirect_offset));
            }
            else if (d.groups_x > 0) { vkCmdDispatch(rc.cmd, d.groups_x, d.groups_y, 1); }
            if (d.predicate.valid()) { vkCmdEndConditionalRenderingEXT(rc.cmd); }
        }

        struct clear_t
        {
            graph::buffer_h buffer;
            u32 words = 0;
        };

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const clear_t& c = *static_cast<const clear_t*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, c.buffer), 0, u64(c.words) * 4, 0);
        }

        void record_hiz(const graph::record_ctx_t& rc, const void* data)
        {
            const hiz_pass_t& h = *static_cast<const hiz_pass_t*>(data);
            if (h.keep) { return; }
            if (h.predicate.valid())
            {
                const VkConditionalRenderingBeginInfoEXT cond = {
                    .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                    .buffer = graph::buffer(*rc.graph, h.predicate),
                    .offset = h.predicate_offset,
                };
                vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
            }
            hiz::record(rc, h.depth, h.hiz, h.mips, h.extent, false, h.view_hash);
            if (h.predicate.valid()) { vkCmdEndConditionalRenderingEXT(rc.cmd); }
        }

        void record_stats(const graph::record_ctx_t& rc, const void* data)
        {
            const stats_pass_t& s = *static_cast<const stats_pass_t*>(data);
            readback::record(rc.cmd, *s.readback, graph::buffer(*rc.graph, s.counters));
        }

        // the newest completed copy of the view's counters
        void collect(view_state_t& vs)
        {
            u32 slot = 0;
            const u32* w = static_cast<const u32*>(readback::take(vs.readback, &slot));
            if (!w) { return; }
            const copy_meta_t& m = vs.meta[slot];
            stats_t s;
            s.valid = true;
            s.counted = m.counted;
            for (u32 p = 0; p < 2; p++)
            {
                s.instances[p] = w[TAU_CC_STAT_INSTANCES + p];
                s.clusters[p] = w[TAU_CC_STAT_CLUSTERS + p];
                s.triangles[p] = w[TAU_CC_STAT_TRIANGLES + p];
            }
            s.occluded_instances = w[TAU_CC_OCCLUDED_INSTANCES];
            s.occluded_clusters = w[TAU_CC_OCCLUDED_CLUSTERS];
            s.overflow = w[TAU_CC_STAT_OVERFLOW];
            s.waits = w[TAU_CC_STAT_WAITS];
            s.wait_max = w[TAU_CC_STAT_WAIT_MAX];
            s.wait_max_run = std::max(vs.stats.wait_max_run, s.wait_max);
            s.capacity = m.capacity;
            s.frozen = m.frozen;
            vs.stats = s;
            if (s.overflow > 0 && !g_overflow_reported)
            {
                TAU_LOG_ERROR("RENDERER", "Geometry culling: {} entries did not fit their list (not drawn)",
                              s.overflow);
                g_overflow_reported = true;
            }
        }

        mat4 to_mat4(const gpu::float4x4& m)
        {
            mat4 out;
            for (i32 r = 0; r < 4; r++)
            {
                for (i32 c = 0; c < 4; c++) { out[c][r] = m.rows[r][c]; }
            }
            return out;
        }

        buffers_t buffers_of(const view_t& v)
        {
            return {
                v.counters, v.batches, v.occluded_instances, v.occluded_clusters, v.clusters, v.lods, v.records, v.hiz,
                v.lights,   v.order};
        }

        graph::pass_h add_dispatch(graph::graph_t& g, const char* name, const view_t& v, pipelines::pipeline_h pipeline,
                                   u32 phase, u32 custom, i32 indirect_offset, u32 groups = 0, u32 cascade = 0,
                                   graph::buffer_h predicate = {}, u32 predicate_offset = 0)
        {
            dispatch_t d;
            d.cascade = cascade;
            d.predicate = predicate;
            d.predicate_offset = predicate_offset;
            d.params = v.params[phase];
            d.pipeline = pipeline;
            d.buffers = buffers_of(v);
            d.custom = custom;
            d.view_hash = v.view_hash;
            d.indirect_offset = indirect_offset;
            d.groups_x = std::min(groups, g_max_dispatch);
            d.groups_y = groups == 0 ? 1 : (groups + g_max_dispatch - 1) / g_max_dispatch;
            const graph::pass_h pass = graph::add_pass(g, name, &record_dispatch, d);
            if (indirect_offset >= 0) { graph::use(g, pass, v.counters, graph::access_e::INDIRECT); }
            graph::use(g, pass, v.counters, graph::access_e::STORAGE_READ_WRITE);
            return pass;
        }

        void use_tables(graph::graph_t& g, graph::pass_h pass, const view_t& v)
        {
            graph::use(g, pass, v.records, graph::access_e::STORAGE_READ);
            graph::use(g, pass, v.instances, graph::access_e::STORAGE_READ);
            graph::use(g, pass, v.parts, graph::access_e::STORAGE_READ);
            if (v.hiz.valid()) { graph::use(g, pass, v.hiz, graph::access_e::SAMPLED); }
        }

        i32 dispatch_offset(u32 which) { return static_cast<i32>((TAU_CC_DISPATCH + which * 3) * 4); }

        // bucket ranges from meshlet totals (the scene's, a light-face layer's); the cluster array's size. lanes: the
        // buckets with a range numbered for the ordered appends (else ~0u)
        u32 bucket_ranges(const u32 (&meshlets)[TAU_CULL_BUCKETS], gpu::CullBucket (&buckets)[TAU_CULL_BUCKETS],
                          view_t& out, u32* lanes = nullptr)
        {
            u32 total = 0;
            if (lanes) { *lanes = 0; }
            for (u32 b = 0; b < TAU_CULL_BUCKETS; b++)
            {
                const u32 want = meshlets[b];
                const u32 cap = std::min(want, MAX_CLUSTERS - total);
                if (cap < want && !g_capacity_reported)
                {
                    TAU_LOG_ERROR("RENDERER", "Geometry culling: more than {} clusters, the rest is not drawn",
                                  MAX_CLUSTERS);
                    g_capacity_reported = true;
                }
                buckets[b] = {total, cap, lanes && cap > 0 ? (*lanes)++ : ~0u, 0};
                out.bucket_capacity[b] = cap;
                total += cap;
            }
            return total;
        }

        void add_clear(graph::graph_t& g, graph::buffer_h buffer, u32 words, const char* name)
        {
            const graph::pass_h clear = graph::add_pass(g, name, &record_clear, clear_t{buffer, words});
            graph::use(g, clear, buffer, graph::access_e::TRANSFER_DST);
        }

        void add_counters_clear(graph::graph_t& g, graph::buffer_h counters, const char* name)
        { add_clear(g, counters, TAU_CC_WORDS, name); }
    } // namespace

    void init()
    {
        g_instances = pipelines::find(SHADER_PATH, "cs_cull_instances");
        g_clusters = pipelines::find(SHADER_PATH, "cs_cull_clusters");
        g_occluded = pipelines::find(SHADER_PATH, "cs_cull_occluded");
        g_args = pipelines::find(SHADER_PATH, "cs_cull_args");

        g_max_dispatch = std::max(ctx.properties.limits.maxComputeWorkGroupCount[0], 1u);
        g_max_mesh_groups = std::max(ctx.caps.max_mesh_groups, 1u);
    }

    void shutdown()
    {
        g_views.clear();
        g_instances = g_clusters = g_occluded = g_args = {};
    }

    void restart()
    {
        g_views.for_each(
            [](view_state_t& vs)
            {
                vs.hiz_valid = false;
                vs.lods_valid = false;
            });
    }

    bool begin(graph::graph_t& g, const cull_desc_t& d, view_t& out)
    {
        const render_scene_t& scene = *d.scene;
        const view_settings_t& set = *d.settings;
        const u32 view_hash = d.view_hash;
        const VkExtent2D extent = d.extent;
        const bool cut = d.cut;
        out = {};
        out.view_hash = view_hash;
        out.extent = extent;
        out.predicate = d.predicate;
        out.predicate_offset = d.predicate_offset;
        const gpu::GlobalData* globals = frame::find_view_globals(view_hash);
        if (!globals) { return false; }

        gpu::CullBucket buckets[TAU_CULL_BUCKETS];
        u32 lanes = 0;
        const u32 total = bucket_ranges(scene.cull_meshlets, buckets, out, &lanes);
        const u32 slots = scene.instances.slots;
        if (total == 0 || slots == 0 || extent.width == 0 || extent.height == 0) { return false; }

        view_state_t& vs = view_state(view_hash);
        collect(vs);
        const f32 lod_error_px = set.graphics.geometry.lod_error_px;
        const geometry_debug_t& debug = set.debug.geometry;

        // what the persistent resources hold no longer applies
        const bool same_scene = vs.generation == scene.generation;
        const VkExtent2D hiz_extent = {std::max((extent.width + 1) / 2, 1u), std::max((extent.height + 1) / 2, 1u)};
        if (!same_scene || vs.hiz_extent.width != hiz_extent.width || vs.hiz_extent.height != hiz_extent.height ||
            !graph::persistent_alive(g, vs.hiz_name.c_str()))
        {
            vs.hiz_valid = false;
        }
        if (!same_scene || cut || vs.lod_slots != slots || !graph::persistent_alive(g, vs.lods_name.c_str()))
        {
            vs.lods_valid = false;
        }
        vs.generation = scene.generation;
        vs.hiz_extent = hiz_extent;
        vs.lod_slots = slots;

        gpu::CullParams p = {};
        p.view_proj = globals->view_proj;
        p.prev_view_proj = globals->prev_view_proj;
        frustum_planes(to_mat4(globals->view_proj), p.frustum);
        if (d.planes) { std::memcpy(p.frustum, d.planes, sizeof(p.frustum)); }
        const f32 focal = std::abs(globals->projection.rows[1][1]);
        const f32 lod_scale = lod_error_px > 0.0f && focal > 0.0f
                                  ? lod_error_px * 2.0f / (static_cast<f32>(extent.height) * focal)
                                  : 0.0f;
        p.camera = vec4(globals->camera_pos.xyz(), lod_scale);

        // frozen: this frame's camera is kept, its Hi-Z built once more; later frames test against both as they
        // were (a lost Hi-Z is rebuilt from what the kept camera sees now)
        if (!debug.freeze) { vs.frozen = false; }
        const bool keep = vs.frozen && vs.hiz_valid;
        if (debug.freeze && !keep)
        {
            vs.frozen = true;
            vs.frozen_camera = p;
        }
        if (vs.frozen)
        {
            p.view_proj = vs.frozen_camera.view_proj;
            p.prev_view_proj = keep ? vs.frozen_camera.view_proj : vs.frozen_camera.prev_view_proj;
            std::memcpy(p.frustum, vs.frozen_camera.frustum, sizeof(p.frustum));
            p.camera = vs.frozen_camera.camera;
        }
        out.frozen = keep;

        out.hiz_mips = hiz::mip_count(extent, TAU_HIZ_MAX_MIPS);

        const u32 batch_capacity = static_cast<u32>(std::min<u64>(scene.cull_batches, MAX_CLUSTERS));
        out.slots = slots;
        out.counters = graph::create_buffer(g, "CullCounters", {TAU_CC_WORDS * 4});
        out.batches = graph::create_buffer(g, "CullBatches", {std::max<u64>(u64(batch_capacity) * 2 * 16, 16)});
        out.occluded_instances = graph::create_buffer(g, "CullWaitingInstances", {u64(slots) * 4});
        out.occluded_clusters = graph::create_buffer(g, "CullWaitingClusters", {u64(total) * 8});
        if (d.clusters.valid())
        {
            out.clusters = d.clusters;
            for (gpu::CullBucket& b : buckets) { b.offset += d.base; }
        }
        else
        {
            out.clusters = graph::create_buffer(g, "VisClusters", {u64(total) * 8 * std::max(d.copies, 1u)});
        }
        out.lods = graph::persistent_buffer(g, vs.lods_name.c_str(), {u64(slots) * 4});
        const VkExtent2D hiz_image = hiz::image_extent(extent, out.hiz_mips);
        out.hiz = graph::persistent_image(g, vs.hiz_name.c_str(),
                                          {.format = VK_FORMAT_R32_SFLOAT,
                                           .width = hiz_image.width,
                                           .height = hiz_image.height,
                                           .mips = out.hiz_mips,
                                           .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        vs.lods_written = out.lods;
        vs.hiz_written = out.hiz;
        out.instances = scene::instances(scene);
        out.clips = scene::clip_planes(scene);
        out.records = scene::cull_records(scene);
        out.parts = geometry::parts(g);
        out.materials = materials::rows(g);
        out.mesh_groups_x = g_max_mesh_groups;
        out.buckets = upload_frame_data(buckets, sizeof(buckets));

        p.buckets = out.buckets;
        p.slot_count = slots;
        p.batch_capacity = batch_capacity;
        p.cluster_capacity = total;
        p.hiz_mips = out.hiz_mips;
        p.forced_lod = debug.forced_lod;
        p.render_size = vec2(static_cast<f32>(extent.width), static_cast<f32>(extent.height));
        p.max_dispatch = g_max_dispatch;
        p.max_mesh_groups = g_max_mesh_groups;
        p.flags = TAU_CULL_FRUSTUM | TAU_CULL_ORDERED | (debug.cone_culling ? TAU_CULL_CONES : 0u) |
                  (vs.lods_valid ? TAU_CULL_LOD_HISTORY : 0u) | (stats::enabled() ? TAU_CULL_STATS : 0u);
        // the ordered appends' status: a region per dispatch, a group's counters at ticket x lanes (the instance pass:
        // batches and waiting instances, the clusters: the buckets with a range and the waiting clusters' list)
        const u32 instance_groups = (slots + GROUP - 1) / GROUP;
        const u32 order_lanes = lanes + 1;
        const u32 cluster_words = batch_capacity * order_lanes;
        const u32 order_instances[2] = {0, instance_groups * 2 + cluster_words};
        const u32 order_clusters[2] = {instance_groups * 2, order_instances[1] + instance_groups * 2};
        const u32 order_waiting = order_clusters[1] + cluster_words;
        out.order_words = order_waiting + (total + GROUP - 1) / GROUP * lanes;
        out.order = graph::create_buffer(g, "CullOrder", {u64(out.order_words) * 4});
        p.order_lanes = order_lanes;
        p.order_waiting = order_waiting;
        for (u32 phase = 0; phase < 2; phase++)
        {
            out.params[phase] = p;
            out.params[phase].phase = phase;
            out.params[phase].order_instances = order_instances[phase];
            out.params[phase].order_clusters = order_clusters[phase];
            // phase 0 needs a Hi-Z from before; phase 1 tests against this frame's
            if (debug.occlusion && (phase == 1 || vs.hiz_valid)) { out.params[phase].flags |= TAU_CULL_OCCLUSION; }
        }
        vs.lods_valid = true;
        vs.hiz_valid = true;

        add_counters_clear(g, out.counters, "CullClear");
        add_clear(g, out.order, out.order_words, "CullOrderClear");
        return true;
    }

    bool begin_cascades(graph::graph_t& g, const render_scene_t& scene, const view_settings_t& set, u32 view_hash,
                        view_t& out)
    {
        out = {};
        out.view_hash = view_hash;
        gpu::CullBucket buckets[TAU_CULL_BUCKETS];
        const u32 total = bucket_ranges(scene.cull_meshlets, buckets, out);
        const u32 slots = scene.instances.slots;
        if (total == 0 || slots == 0) { return false; }

        const u32 batch_capacity = static_cast<u32>(std::min<u64>(scene.cull_batches, MAX_CLUSTERS));
        out.slots = slots;
        out.counters = graph::create_buffer(g, "CascadeCullCounters", {TAU_CC_WORDS * 4});
        out.batches = graph::create_buffer(g, "CascadeCullBatches", {std::max<u64>(u64(batch_capacity) * 16, 16)});
        out.clusters = graph::create_buffer(g, "CascadeClusters", {u64(total) * 8});
        out.instances = scene::instances(scene);
        out.clips = scene::clip_planes(scene);
        out.records = scene::cull_records(scene);
        out.parts = geometry::parts(g);
        out.materials = materials::rows(g);
        out.mesh_groups_x = g_max_mesh_groups;
        out.buckets = upload_frame_data(buckets, sizeof(buckets));

        gpu::CullParams p = {};
        p.buckets = out.buckets;
        p.slot_count = slots;
        p.batch_capacity = batch_capacity;
        p.cluster_capacity = total;
        p.forced_lod = set.debug.geometry.forced_lod;
        p.max_dispatch = g_max_dispatch;
        p.max_mesh_groups = g_max_mesh_groups;
        p.flags = TAU_CULL_CASCADE;
        p.lod_texels = set.graphics.shadows.lod_error_texels;
        out.params[0] = p;
        return true;
    }

    void cull_cascade(graph::graph_t& g, const view_t& v, u32 cascade, graph::buffer_h cascades)
    {
        using graph::access_e;
        add_counters_clear(g, v.counters, "CascadeCullClear");
        // a cascade that keeps its quadrant skips the instance pass; the cleared counters then draw nothing
        graph::pass_h pass =
            add_dispatch(g, "CascadeCullInstances", v, g_instances, 0, 0, -1, (v.slots + GROUP - 1) / GROUP, cascade,
                         cascades, offsetof(gpu::DirLightCascades, renders) + cascade * 4);
        use_tables(g, pass, v);
        graph::use(g, pass, cascades, access_e::STORAGE_READ);
        graph::use(g, pass, cascades, access_e::CONDITIONAL);
        graph::use(g, pass, v.batches, access_e::STORAGE_WRITE);
        add_dispatch(g, "CascadeCullArgs", v, g_args, 0, 0, -1, 1, cascade);
        pass = add_dispatch(g, "CascadeCullClusters", v, g_clusters, 0, 0, dispatch_offset(TAU_CC_DISPATCH_CLUSTERS_0),
                            0, cascade);
        use_tables(g, pass, v);
        graph::use(g, pass, cascades, access_e::STORAGE_READ);
        graph::use(g, pass, v.batches, access_e::STORAGE_READ);
        graph::use(g, pass, v.clusters, access_e::STORAGE_WRITE);
        add_dispatch(g, "CascadeCullArgs", v, g_args, 0, 1, -1, 1, cascade);
    }

    bool begin_faces(graph::graph_t& g, const render_scene_t& scene, const view_settings_t& set, u32 view_hash,
                     const faces_t& f, view_t& out)
    {
        out = {};
        out.view_hash = view_hash;
        gpu::CullBucket buckets[TAU_CULL_BUCKETS];
        const u32 total = bucket_ranges(f.meshlets, buckets, out);
        if (total == 0 || f.pair_count == 0) { return false; }

        const u32 batch_capacity = static_cast<u32>(std::min<u64>(f.batches, MAX_CLUSTERS));
        out.slots = f.pair_count;
        out.counters = graph::create_buffer(g, "FaceCullCounters", {TAU_CC_WORDS * 4});
        out.batches = graph::create_buffer(g, "FaceCullBatches", {std::max<u64>(u64(batch_capacity) * 16, 16)});
        out.clusters = graph::create_buffer(g, "FaceClusters", {u64(total) * 8});
        out.instances = scene::instances(scene);
        out.clips = scene::clip_planes(scene);
        out.records = scene::cull_records(scene);
        out.parts = geometry::parts(g);
        out.materials = materials::rows(g);
        out.lights = f.lights;
        out.mesh_groups_x = g_max_mesh_groups;
        out.buckets = upload_frame_data(buckets, sizeof(buckets));

        gpu::CullParams p = {};
        p.buckets = out.buckets;
        p.slot_count = f.pair_count;
        p.batch_capacity = batch_capacity;
        p.cluster_capacity = total;
        p.forced_lod = set.debug.geometry.forced_lod;
        p.max_dispatch = g_max_dispatch;
        p.max_mesh_groups = g_max_mesh_groups;
        p.flags = TAU_CULL_LIGHT_FACES;
        p.lod_texels = set.graphics.shadows.lod_error_texels;
        p.pairs = f.pairs;
        p.faces = f.faces;
        out.params[0] = p;
        return true;
    }

    void cull_faces(graph::graph_t& g, const view_t& v)
    {
        using graph::access_e;
        add_counters_clear(g, v.counters, "FaceCullClear");
        graph::pass_h pass =
            add_dispatch(g, "FaceCullInstances", v, g_instances, 0, 0, -1, (v.slots + GROUP - 1) / GROUP);
        use_tables(g, pass, v);
        graph::use(g, pass, v.lights, access_e::STORAGE_READ);
        graph::use(g, pass, v.batches, access_e::STORAGE_WRITE);
        add_dispatch(g, "FaceCullArgs", v, g_args, 0, 0, -1, 1);
        pass = add_dispatch(g, "FaceCullClusters", v, g_clusters, 0, 0, dispatch_offset(TAU_CC_DISPATCH_CLUSTERS_0));
        use_tables(g, pass, v);
        graph::use(g, pass, v.lights, access_e::STORAGE_READ);
        graph::use(g, pass, v.batches, access_e::STORAGE_READ);
        graph::use(g, pass, v.clusters, access_e::STORAGE_WRITE);
        add_dispatch(g, "FaceCullArgs", v, g_args, 0, 1, -1, 1);
    }

    void cull(graph::graph_t& g, const view_t& v, u32 phase)
    {
        using graph::access_e;
        if (phase == 0)
        {
            // the later passes run from its counters: skipped, they draw nothing
            graph::pass_h pass = add_dispatch(g, "CullInstances", v, g_instances, 0, 0, -1,
                                              (v.slots + GROUP - 1) / GROUP, 0, v.predicate, v.predicate_offset);
            if (v.predicate.valid()) { graph::use(g, pass, v.predicate, access_e::CONDITIONAL); }
            use_tables(g, pass, v);
            graph::use(g, pass, v.order, access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, v.lods, access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, v.batches, access_e::STORAGE_WRITE);
            graph::use(g, pass, v.occluded_instances, access_e::STORAGE_WRITE);

            add_dispatch(g, "CullArgs", v, g_args, 0, 0, -1, 1);

            pass = add_dispatch(g, "CullClusters", v, g_clusters, 0, 0, dispatch_offset(TAU_CC_DISPATCH_CLUSTERS_0));
            use_tables(g, pass, v);
            graph::use(g, pass, v.order, access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, v.batches, access_e::STORAGE_READ);
            graph::use(g, pass, v.clusters, access_e::STORAGE_WRITE);
            graph::use(g, pass, v.occluded_clusters, access_e::STORAGE_WRITE);

            add_dispatch(g, "CullArgs", v, g_args, 0, 1, -1, 1);
            return;
        }

        graph::pass_h pass =
            add_dispatch(g, "CullInstances", v, g_instances, 1, 0, dispatch_offset(TAU_CC_DISPATCH_INSTANCES_1));
        use_tables(g, pass, v);
        graph::use(g, pass, v.order, access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, v.lods, access_e::STORAGE_READ);
        graph::use(g, pass, v.occluded_instances, access_e::STORAGE_READ);
        graph::use(g, pass, v.batches, access_e::STORAGE_READ_WRITE);

        add_dispatch(g, "CullArgs", v, g_args, 1, 2, -1, 1);

        pass = add_dispatch(g, "CullClusters", v, g_clusters, 1, 0, dispatch_offset(TAU_CC_DISPATCH_CLUSTERS_1));
        use_tables(g, pass, v);
        graph::use(g, pass, v.order, access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, v.batches, access_e::STORAGE_READ);
        graph::use(g, pass, v.clusters, access_e::STORAGE_READ_WRITE);

        pass = add_dispatch(g, "CullWaiting", v, g_occluded, 1, 0, dispatch_offset(TAU_CC_DISPATCH_OCCLUDED));
        use_tables(g, pass, v);
        graph::use(g, pass, v.order, access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, v.occluded_clusters, access_e::STORAGE_READ);
        graph::use(g, pass, v.clusters, access_e::STORAGE_READ_WRITE);

        add_dispatch(g, "CullArgs", v, g_args, 1, 3, -1, 1);
    }

    void build_hiz(graph::graph_t& g, const view_t& v, graph::image_h depth)
    {
        const hiz_pass_t data = {v.hiz,       depth,    v.hiz_mips,  v.extent,
                                 v.view_hash, v.frozen, v.predicate, v.predicate_offset};
        const graph::pass_h pass = graph::add_pass(g, "HiZ", &record_hiz, data);
        if (v.predicate.valid()) { graph::use(g, pass, v.predicate, graph::access_e::CONDITIONAL); }
        graph::use(g, pass, depth, graph::access_e::SAMPLED);
        graph::use(g, pass, v.hiz, graph::access_e::STORAGE_READ_WRITE);
    }

    void finish(graph::graph_t& g, const view_t& v)
    {
        view_state_t* vs = g_views.find(v.view_hash);
        if (!vs) { return; }
        if (!vs->readback.valid()) { readback::create(vs->readback, READBACK_WORDS * 4, "readback: culling stats"); }
        copy_meta_t& m = vs->meta[g.frame_slot];
        m.capacity = 0;
        for (const u32 c : v.bucket_capacity) { m.capacity += c; }
        m.frozen = v.frozen;
        m.counted = (v.params[0].flags & TAU_CULL_STATS) != 0u;
        const graph::pass_h pass = graph::add_pass(g, "CullStats", &record_stats,
                                                   stats_pass_t{v.counters, &vs->readback}, graph::PASS_SIDE_EFFECT);
        graph::use(g, pass, v.counters, graph::access_e::TRANSFER_SRC);
    }

    void commit(const graph::graph_t& g)
    {
        // what did not run holds an older frame's: the next frame starts them over
        g_views.for_each(
            [&g](view_state_t& vs)
            {
                if (vs.lods_written.valid() && graph::failed(g, vs.lods_written)) { vs.lods_valid = false; }
                if (vs.hiz_written.valid() && graph::failed(g, vs.hiz_written)) { vs.hiz_valid = false; }
                vs.lods_written = {};
                vs.hiz_written = {};
            });
    }

    void draw_buckets(const graph::record_ctx_t& rc, const bucket_draws_t& d)
    {
        const VkBuffer args = graph::buffer(*rc.graph, d.counters);
        pipelines::pipeline_h bound;
        for (u32 b = 0; b < TAU_CULL_BUCKETS; b++)
        {
            if (d.capacity[b] == 0) { continue; }
            const u32 kind = b % TAU_CULL_KINDS;
            const bool clipped = kind == TAU_CULL_KIND_CLIPPED;
            const pipelines::pipeline_h pipeline = kind == 0 ? d.opaque
                                                   : clipped ? d.clipped
                                                             : pipelines::kernel(d.masked, 0, kind - 1);
            // a missing kernel is handle 0, as `bound` is before the first: a draw without a pipeline loses the GPU
            if (!bound.valid() || !(pipeline == bound))
            {
                if (!pipelines::bind(rc, pipeline, d.globals)) { continue; }
                bound = pipeline;
            }
            if (d.raster_modes)
            {
                pipelines::set_raster(rc.cmd, static_cast<pipelines::raster_mode_e>(b / TAU_CULL_KINDS));
            }
            pipelines::push(rc.cmd, {d.params, clipped ? d.clips : 0, b | d.phase << 8, 0});
            const VkDeviceSize slot = d.phase * TAU_CULL_BUCKETS + b;
            if (ctx.caps.mesh_shader)
            {
                vkCmdDrawMeshTasksIndirectEXT(rc.cmd, args, (TAU_CC_DRAWS + slot * 3) * 4, 1, 12);
            }
            else
            {
                vkCmdDrawIndirect(rc.cmd, args, (TAU_CC_VERTEX_DRAWS + slot * 4) * 4, 1, 16);
            }
        }
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const view_state_t* vs = g_views.find(view_hash);
        if (!vs || !vs->stats.valid)
        {
            out.line("culling: no stats");
            return;
        }
        const stats_t& s = vs->stats;
        if (!s.counted)
        {
            out.line("culling: not counted (stats off); cluster capacity {}{}{}", s.capacity,
                     s.overflow > 0 ? ", OVERFLOW" : "", s.frozen ? ", frozen" : "");
            return;
        }
        out.line(
            "culling: instances {} + {}, clusters {} + {}, triangles {} + {} (phase 0 + 1); held back {} instances, "
            "{} clusters; cluster capacity {}{}{}",
            s.instances[0], s.instances[1], s.clusters[0], s.clusters[1], s.triangles[0], s.triangles[1],
            s.occluded_instances, s.occluded_clusters, s.capacity, s.overflow > 0 ? ", OVERFLOW" : "",
            s.frozen ? ", frozen" : "");
        out.line("culling look-back: {} waiting polls, at most {} in one (last frame); at most {} in one since start",
                 s.waits, s.wait_max, s.wait_max_run);
    }

    u32 max_dispatch() { return g_max_dispatch; }
} // namespace tau::renderer::geometry_cull
