#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// the local lights' shadow atlas (light_shadows.slang): square faces in groups of 6, a point, tube or rect light takes
// a group (its cube faces), a spot one face of a group of spots. Each frame the lights that matter most around the main
// view's cameras (its own, its regions': regions.h) keep or get theirs; a face renders again only when its light
// changed or a caster in range moved, at most the preset's budget per frame. While something moves (for MOVING_S after
// it last moved) a face starts from its tile in a second atlas that holds the static casters alone and the moving ones
// are drawn over the copy; while nothing moves the static casters go straight into the atlas. A light reads its faces
// once all were rendered, fading in; a dropped one fades out before its tiles go. A light's untested share (no faces,
// or fading) takes the tested lights' visibility ratio, or a ray (shadows.untested_rays: the screen's brightest few per
// pixel, a hit's shadow budget)
namespace tau::renderer::light_shadows
{
    void init();
    void shutdown();

    // after scene::derive and regions::plan, before scene::build (it writes the light rows' shadow_tile /
    // shadow_fade): the lights around view's cameras keep or get tiles, the casters that changed invalidate faces,
    // this frame's faces are picked
    void update(graph::graph_t& g, render_scene_t& scene, const view_settings_t& set,
                const frame::lighting_inputs_t& lighting, const frame::render_view_t* view, f32 dt);
    // the next update starts the atlas over as at a load: tiles, fades, the round robin (measure::start)
    void restart();
    // before the lighting: this frame's faces into the atlas, their min / max; fills w.local_shadows
    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* scene);
    // the view's LOCAL_SHADOWS debug view
    void view(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v,
              const render_scene_t* scene);
    // after execute (also when the view graph did not run): faces whose passes did not run are picked again, their
    // tiles as before the frame
    void commit(const graph::graph_t& g);
    // after compile, before execute
    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals);
    // what reads the atlas (the lighting)
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::local_shadows_t& ls);

    struct stats_t
    {
        bool valid = false;
        // lights reading their faces, lights the atlas holds (all cube lights)
        u32 shadowed = 0;
        u32 groups = 0;
        // candidates around the view, those with an untested share (no faces, or fading), shadowed lights with one
        // anywhere (out of view: the hits')
        u32 candidates = 0;
        u32 untested = 0;
        u32 untested_world = 0;
        u32 faces = 0;
        // frames the longest-waiting light has been missing current faces; the most since the scene (after its
        // first 240 updates)
        u32 pending = 0;
        u32 pending_max = 0;
        // casters drawn over the static tiles
        u32 moving = 0;
    };
    stats_t stats();
    // after update: a shadowed light has an untested share (Light.shadow_fade < 1)
    bool untested();
    // an untested light around a view: the main view's candidates; another view: any; another world's view: all of them
    bool untested_around(const frame::world_targets_t& w, u32 view_hash);
    // the screen passes' untested switch for a view: TAU_LIGHT_REFS_UNTESTED and an untested light around it
    bool untested_in_view(const frame::world_targets_t& w, u32 view_hash);
    // a local light may take a ray at some pixel of the view: untested_in_view, or no atlas for a light that casts
    bool rays_in_view(const frame::world_targets_t& w, u32 view_hash);
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::light_shadows
