#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

#include <span>

namespace tau::renderer
{
    struct render_scene_t;
    struct view_settings_t;
} // namespace tau::renderer
namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// view regions (regions.slang, tau_regions.slang): the main view's pixels on an enabled view_link_t surface show the
// far side, drawn into the view's own visibility buffer and depth through its camera carried across the link. Per
// region a cull through the far side's pyramid (its own Hi-Z and LOD history), a prepass clipped at the exit and kept
// to the region's pixels, its clusters after the view's in one array, a resolve with its own camera. The G-buffer then
// holds the far side as the main camera sees it (depth, normals, motion), so the screen passes run unchanged; the
// passes that need the world (lights, rays, caches) carry a region pixel there through tau_regions.slang. A region's
// pixels show more links up to view_links.max_depth; past it, or beyond max_regions, a surface shows its own material.
// At the seam a screen read landing on another region's pixel is a miss: filter taps weigh nothing, marches and screen
// reuse find no hit there, history taps are rejected (last frame's region image beside this frame's, its ids carried
// over by the regions' keys)
namespace tau::renderer::regions
{
    void init();
    void shutdown();

    struct region_t
    {
        // 1-based: the region image's value; the list holds the levels in order
        u32 id = 0;
        // 0: the view's own pixels
        u32 parent = 0;
        u32 level = 1;
        // its cull state's and globals' key, kept while the chain of links is
        u32 view_hash = 0;
        // the view's camera space as its G-buffer holds it to the world the region shows; last frame's (the motion)
        mat4 to_world;
        mat4 prev_to_world;
        // the far side through the surface (world, kept where dot(xyz, p) + w >= 0): the exit plane, the edges
        vec4 planes[6];
        // the surface in the view's camera space as its G-buffer holds it (the camera's side >= 0)
        vec4 plane;
        // the camera carried across
        frame::render_view_t view;
        // a jump of that camera: its LOD history starts over
        bool cut = false;
        // the instances of the surface it shows through
        u32 first_slot = 0;
        u32 slot_count = 0;
        // its own world grids around its camera (lights, decals, reflection probes; frame.h
        // view_targets_t::region_grids): view_links.region_grids, pixels as last read back, its camera past the view's
        // finest light grid cascade
        bool grids = false;
    };

    // after the views resolve: the main view's regions this frame (none without links or below the FULL level), at
    // most slots (the globals slots left). carry: the main view rebased (frame::rebase_view); it continues only from
    // last frame's region it was carried out of, else it is cut. begin renumbers last frame's region image to match
    void plan(const frame::render_view_t& main, const render_scene_t* scene, const view_settings_t& set, u32 slots,
              u64 frame_number, const mat4* carry);
    std::span<const region_t> list();
    // the deepest level planned (0: none)
    u32 levels();

    // visbuffer, the main view after its own prepass: the region image (last frame's beside it), counts and table.
    // drawn false (none this frame, or they did not fit): a frame after the last one still keeps the image (all the
    // view's own) for the histories reading last frame's
    void begin(graph::graph_t& g, frame::view_targets_t& t, bool drawn);
    // a level's surfaces into the region image (their pixels in the parent region), their counts and rectangles
    void add_mask(graph::graph_t& g, const frame::view_targets_t& t, u32 level, graph::buffer_h clusters);
    // the level's pixels emptied (no cluster, depth 0) for its prepasses
    void add_reset(graph::graph_t& g, const frame::view_targets_t& t, u32 level);
    // after every resolve: the region pixels' normals into the view's camera space
    void add_normals(graph::graph_t& g, const frame::view_targets_t& t);
    // a region's own depth into out for a pass drawing in its world (the transparent surfaces): over its rectangle its
    // pixels' depth, a deeper link's surface where the view goes on through it, the nearest elsewhere (out cleared to
    // it); region 0: the view's own, the whole image. An empty region draws nothing (predicate_offset)
    void add_depth(graph::graph_t& g, const frame::view_targets_t& t, u32 region, graph::image_h out);
    // the conditional rendering of a region's draws: its pixel count in t.regions.counts
    u32 predicate_offset(u32 region);
    // a region's draws and dispatches between the two are skipped without pixels of its own; region 0: nothing is
    void begin_if_seen(const graph::record_ctx_t& rc, graph::buffer_h counts, u32 region);
    void end_if_seen(const graph::record_ctx_t& rc, u32 region);
    // a pass reading region pixels or last frame's (tau_regions.slang)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t);
    // the view's world passes take their region kernels (the REGIONS switch)
    bool active(const frame::view_targets_t& t);
    // after compile: the main view's GlobalData.regions / region_ids / prev_region_ids
    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals);
    // a region's pixels as last read back (its chain's view_hash), ~0u: none read yet
    u32 pixels(u32 view_hash);
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::regions
