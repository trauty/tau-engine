#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

namespace tau::renderer
{
    struct render_scene_t;
    struct view_settings_t;
    namespace stats { struct sink_t; } // namespace stats
} // namespace tau::renderer

// two-phase GPU culling of a view's geometry into buckets of visible clusters (geometry_cull.slang); the visibility
// buffer draws them between the phases. per view: the Hi-Z built between the phases and the last LOD per slot persist
namespace tau::renderer::geometry_cull
{
    void init();
    void shutdown();

    struct view_t
    {
        u32 view_hash = 0;
        // per phase, without the buffer addresses (resolved at record time)
        gpu::CullParams params[2]{};
        graph::buffer_h counters;
        graph::buffer_h batches;
        graph::buffer_h occluded_instances;
        graph::buffer_h occluded_clusters;
        graph::buffer_h clusters;
        graph::buffer_h lods;
        graph::image_h hiz;
        // the main view's ordered appends (TAU_CULL_ORDERED): their status words
        graph::buffer_h order;
        u32 order_words = 0;
        // the scene's tables the passes read
        graph::buffer_h instances;
        graph::buffer_h records;
        graph::buffer_h parts;
        graph::buffer_h materials;
        // the clipped bucket's planes (scene::clip_planes)
        graph::buffer_h clips;
        // the light-face mode's light table
        graph::buffer_h lights;
        VkDeviceAddress buckets = 0;
        u32 slots = 0;
        u32 hiz_mips = 0;
        VkExtent2D extent{};
        // per bucket: its range in the cluster array; empty ones draw nothing
        u32 bucket_capacity[TAU_CULL_BUCKETS] = {};
        u32 mesh_groups_x = 0;
        // the Hi-Z is kept as it is
        bool frozen = false;
        // cull_desc_t's
        graph::buffer_h predicate;
        u32 predicate_offset = 0;
    };

    // a screen view's cull
    struct cull_desc_t
    {
        const render_scene_t* scene = nullptr;
        const view_settings_t* settings = nullptr;
        u32 view_hash = 0;
        VkExtent2D extent{};
        // a camera cut: the LOD history starts over
        bool cut = false;
        // the cluster array: this view's own with room for copies views' (its own first), or another view's from base
        // on (a region's, regions.h)
        u32 copies = 1;
        graph::buffer_h clusters;
        u32 base = 0;
        // world planes in place of the camera's frustum (kept where dot(xyz, p) + w >= 0); null: the frustum
        const vec4* planes = nullptr;
        // the passes skipped while the u32 at predicate_offset is 0 (an empty region)
        graph::buffer_h predicate;
        u32 predicate_offset = 0;
    };
    // after the view's globals are filled; false: nothing to cull (nothing drawable)
    bool begin(graph::graph_t& g, const cull_desc_t& d, view_t& out);
    // every view's next frame tests nothing against an earlier Hi-Z and starts its LOD history over (measure::start)
    void restart();
    // phase 0: instances against last frame's Hi-Z, then their clusters; phase 1: what phase 0 held back, against
    // this frame's
    void cull(graph::graph_t& g, const view_t& v, u32 phase);
    // the directional light cascades' casters (TAU_CULL_CASCADE): one phase against a cascade's drawn rect, no Hi-Z, no
    // LOD history, the scene's buckets; false: nothing drawable. The lists are reused cascade after cascade
    bool begin_cascades(graph::graph_t& g, const render_scene_t& scene, const view_settings_t& set, u32 view_hash,
                        view_t& out);
    // clears the lists, then fills them with what this cascade draws (nothing when it keeps its quadrant); cascades:
    // the fitted DirLightCascades the globals point at
    void cull_cascade(graph::graph_t& g, const view_t& v, u32 cascade, graph::buffer_h cascades);

    // a light-face layer (TAU_CULL_LIGHT_FACES): the (instance | face << TAU_LIGHT_FACE_SHIFT) pairs the CPU found in
    // this frame's faces, sized by their meshlets per bucket (an instance may draw into several faces)
    struct faces_t
    {
        VkDeviceAddress pairs = 0;
        u32 pair_count = 0;
        // LightFace per face
        VkDeviceAddress faces = 0;
        graph::buffer_h lights;
        u32 meshlets[TAU_CULL_BUCKETS] = {};
        u64 batches = 0;
    };
    // one phase, no Hi-Z, no LOD history; false: nothing to cull
    bool begin_faces(graph::graph_t& g, const render_scene_t& scene, const view_settings_t& set, u32 view_hash,
                     const faces_t& f, view_t& out);
    // the pairs' levels and clusters into the lists
    void cull_faces(graph::graph_t& g, const view_t& v);

    // the Hi-Z from the depth as it is now (kept while frozen)
    void build_hiz(graph::graph_t& g, const view_t& v, graph::image_h depth);
    // the view's counters read back (a screen view's), collected when this frame completed
    void finish(graph::graph_t& g, const view_t& v);
    // after execute (also when the view graph did not run): a Hi-Z or LOD history not written is not read next frame
    void commit(const graph::graph_t& g);

    // a pass's draws of a phase's buckets: each bucket with a range through its kind's kernel (opaque, the masked
    // one of its class, or the clipped one with clips at pc.material_buffer), pushing params and bucket | phase << 8
    struct bucket_draws_t
    {
        pipelines::pipeline_h opaque;
        pipelines::family_h masked;
        pipelines::pipeline_h clipped;
        VkDeviceAddress clips = 0;
        graph::buffer_h counters;
        VkDeviceAddress params = 0;
        const u32* capacity = nullptr;
        u32 phase = 0;
        u32 globals = 0;
        // the bucket's raster mode set per draw (dynamic cull)
        bool raster_modes = false;
    };
    // mesh shaders: a workgroup per cluster; without: each cluster's triangle slots (TAU_MESHLET_SLOT_VERTICES)
    void draw_buckets(const graph::record_ctx_t& rc, const bucket_draws_t& d);

    // the view's counters from the newest completed frame (stats provider)
    void write_stats(u32 view_hash, stats::sink_t& out);
    // compute workgroups per dispatch dimension (indirect arguments split above it)
    u32 max_dispatch();
} // namespace tau::renderer::geometry_cull
